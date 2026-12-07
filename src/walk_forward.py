"""Expanding-window walk-forward CV engine (ported from project 3, Session 4).

Protocol: train on every month from the panel start through month T, skip month
T+1 (purge gap), predict month T+2, then roll forward one month and repeat.
Minimum training window is 36 months.

Adapted from project 3 only in the panel it reads. The Russell 2000 matrix runs
2016-09..2024-12 (Session 1's SimFin price file starts 2016-09, not the
2016-01 the brief assumed), so the first prediction is **2019-10** and there are
**63** OOS months rather than the ~70 from February 2019 the brief projected.
Everything else -- expanding window, 1-month purge, inner 3-fold CV -- is
identical, so the IC figures are directly comparable to project 3's.

Why no in-loop re-ranking is needed: the feature matrix is already
cross-sectionally ranked *within each month*. Per-month ranking is self-contained
-- it uses only that month's contemporaneous cross-section, never any cross-time
statistic -- so it carries no look-ahead. The only cross-time choices the engine
makes are (a) which rows are eligible for training (months <= T) and (b) the
1-month purge, which breaks the autocorrelation between the last training target
and the first test prediction. Missing values were median-filled to rank 0.5 in
Session 1, so the models receive a complete matrix.

Output: one row per predicted stock-month with columns
    date, ticker, predicted_rank, realized_rank, realized_return
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MATRIX = DATA_DIR / "feature_matrix_r2000.parquet"
COVERAGE = DATA_DIR / "feature_coverage_r2000.csv"

META_COLS = ["date", "ticker", "forward_return", "forward_return_rank", "sector"]
MIN_TRAIN = 36
PURGE = 1


def feature_blocks() -> dict[str, list[str]]:
    """{'traditional': [...67...], 'alt': [...9...]} from the Session 3 coverage file."""
    cov = pd.read_csv(COVERAGE)
    return {b: list(g["feature"]) for b, g in cov.groupby("block")}


def alt_source_of(feature: str) -> str | None:
    """Which alt-data source a feature came from, for leave-one-source-out."""
    cov = pd.read_csv(COVERAGE).set_index("feature")
    if feature not in cov.index or cov.loc[feature, "block"] != "alt":
        return None
    return str(cov.loc[feature, "category"])


def load_matrix() -> tuple[pd.DataFrame, list[str], np.ndarray]:
    df = pd.read_parquet(MATRIX)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
    features = [c for c in df.columns if c not in META_COLS]
    months = np.sort(df["date"].unique())
    # integer month id per row (position in the sorted month list)
    month_id = {m: i for i, m in enumerate(months)}
    df["_mid"] = df["date"].map(month_id).astype(int)
    return df, features, months


def window_summary(df: pd.DataFrame, months: np.ndarray) -> dict:
    """Describe the walk-forward schedule without running any model."""
    steps = []
    for p in range(MIN_TRAIN + PURGE, len(months)):
        train_ids = df["_mid"] <= (p - 1 - PURGE)
        steps.append({
            "predict_month": pd.Timestamp(months[p]),
            "train_months": p - PURGE,          # count of months in training
            "train_rows": int(train_ids.sum()),
        })
    s = pd.DataFrame(steps)
    return {
        "n_steps": len(s),
        "first_prediction": s["predict_month"].min(),
        "last_prediction": s["predict_month"].max(),
        "avg_train_rows": float(s["train_rows"].mean()),
        "first_train_months": int(s["train_months"].min()),
        "last_train_months": int(s["train_months"].max()),
        "schedule": s,
    }


def run_walk_forward(
    model, df=None, features=None, months=None, retune_every=1,
    collect_shap=False, verbose=True,
):
    """Run the expanding-window loop for one model.

    ``model`` may be either a zero-arg factory (a fresh model per step -- used by
    the cheap linear baselines) or a persistent model instance (reused across
    steps so LightGBM can carry tuned hyperparameters between annual re-tunes).

    ``retune_every`` re-tunes only on steps where ``step % retune_every == 0``
    (applies to the persistent-instance path). ``collect_shap`` additionally
    gathers per-window mean|SHAP| importances from models exposing
    ``shap_importance``.

    Returns the predictions dataframe, or ``(predictions, shap_by_window)`` when
    ``collect_shap`` is True (shap_by_window: index=feature, columns=predict month).
    """
    if df is None:
        df, features, months = load_matrix()

    is_factory = callable(model) and not hasattr(model, "predict")
    X_all = df[features]
    y_all = df["forward_return_rank"].to_numpy()
    mid_all = df["_mid"].to_numpy()

    preds = []
    shap_cols = {}
    t0 = time.time()
    first_p = MIN_TRAIN + PURGE                 # first predictable month index (=37)
    for step, p in enumerate(range(first_p, len(months))):
        train_mask = (mid_all <= p - 1 - PURGE) & ~np.isnan(y_all)
        test_mask = mid_all == p
        if train_mask.sum() < 100 or test_mask.sum() == 0:
            continue

        m = model() if is_factory else model
        retune = (step % retune_every == 0)
        m.fit(X_all[train_mask], y_all[train_mask],
              months=mid_all[train_mask], retune=retune)
        pred = m.predict(X_all[test_mask])

        test = df.loc[test_mask, ["date", "ticker", "forward_return_rank", "forward_return"]]
        preds.append(pd.DataFrame({
            "date": test["date"].to_numpy(),
            "ticker": test["ticker"].to_numpy(),
            "predicted_rank": pred,
            "realized_rank": test["forward_return_rank"].to_numpy(),
            "realized_return": test["forward_return"].to_numpy(),
        }))
        if collect_shap and hasattr(m, "shap_importance"):
            shap_cols[pd.Timestamp(months[p])] = m.shap_importance(X_all[test_mask])
        if verbose and (step % 12 == 0 or p == len(months) - 1):
            extra = ""
            if not is_factory and hasattr(m, "best_params_") and m.best_params_ is not None and retune:
                extra = f"  retuned(IC={getattr(m,'best_inner_ic_',float('nan')):.3f})"
            print(f"  [{step+1:>2}] predict {pd.Timestamp(months[p]).date()}  "
                  f"train_months={p-PURGE} train_rows={train_mask.sum():>5}  "
                  f"({time.time()-t0:.0f}s){extra}", flush=True)

    out = pd.concat(preds, ignore_index=True)
    if verbose:
        print(f"  done: {len(out)} predictions over {out['date'].nunique()} months "
              f"in {time.time()-t0:.0f}s")
    if collect_shap:
        shap_df = pd.DataFrame(shap_cols)
        return out, shap_df
    return out
