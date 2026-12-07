"""Session 5 driver: LM baseline, regime/sector/turnover analysis, all charts.

Reuses the cached Session 4 predictions. The one new model run is the
Loughran-McDonald EDGAR feature added on top of the combined model, to measure
what a free text signal buys (and, by extension, what the funded LLM scoring
would improve on). That run is resumable via its predictions parquet.

Outputs: data/session5_results.json and the seven figures in results/.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

import analysis as an  # noqa: E402
import evaluation as ev  # noqa: E402
import features_lm as flm  # noqa: E402
import plots  # noqa: E402
import portfolio as pf  # noqa: E402
import walk_forward as wf  # noqa: E402
from models import LightGBMModel  # noqa: E402

LABELS = ["trad_ridge", "trad_lgbm", "alt_ridge", "alt_lgbm",
          "combined_ridge", "combined_lgbm"]


def load_predictions() -> dict[str, pd.DataFrame]:
    return {lb: pd.read_parquet(DATA / f"predictions_{lb}.parquet") for lb in LABELS}


def run_lm_config(df, features, months, force=False):
    """combined + LM walk-forward; returns predictions (cached)."""
    out = DATA / "predictions_combined_lgbm_plus_lm.parquet"
    if out.exists() and not force:
        print(f"[combined+lm] cached ({len(pd.read_parquet(out)):,} rows)", flush=True)
        return pd.read_parquet(out)
    print(f"[combined+lm] {len(features)} features, LightGBM ...", flush=True)
    t0 = time.time()
    preds = wf.run_walk_forward(LightGBMModel(n_jobs=10), df=df, features=features,
                                months=months, retune_every=12, verbose=True)
    preds.to_parquet(out, compression="snappy", index=False)
    print(f"[combined+lm] saved in {time.time()-t0:.0f}s", flush=True)
    return preds


def build_lm_matrix(base_df, features):
    """Attach lm_sentiment as an extra column on the loaded matrix, in place."""
    dates = pd.DatetimeIndex(sorted(base_df["date"].unique()))
    wide = flm.lm_feature(dates)
    long = wide.stack().rename("lm_sentiment")
    long.index.names = ["date", "ticker"]
    long = long.reset_index()
    # cross-sectional winsor+rank+median-fill, matching every other feature
    def _wr(s):
        if s.notna().sum() == 0:
            return s
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        return s.clip(lo, hi).rank(pct=True)
    long["lm_sentiment"] = long.groupby("date")["lm_sentiment"].transform(_wr)
    merged = base_df.merge(long, on=["date", "ticker"], how="left")
    merged["lm_sentiment"] = merged["lm_sentiment"].fillna(0.5)
    return merged, features + ["lm_sentiment"]


def main() -> None:
    force = "--force" in sys.argv
    preds = load_predictions()
    s4 = json.loads((DATA / "session4_results.json").read_text())
    blocks = wf.feature_blocks()
    alt = blocks["alt"]
    matrix = pd.read_parquet(DATA / "feature_matrix_r2000.parquet")
    matrix["date"] = pd.to_datetime(matrix["date"])

    results: dict = {}

    # ---------------------------------------------------- LM baseline --
    lm = {"available": flm.OUT_PATH.exists()}
    if lm["available"]:
        df, feats, months = wf.load_matrix()
        combined = blocks["traditional"] + alt
        df2, feats2 = build_lm_matrix(df, combined)
        # rebuild month ids on the augmented frame (load_matrix set them on df)
        df2["_mid"] = df["_mid"].values
        lm_pred = run_lm_config(df2, feats2, months, force=force)
        m = ev.compute_marginal_ic(lm_pred, preds["combined_lgbm"])
        m.pop("series")
        lm_scored = pd.read_parquet(flm.OUT_PATH)
        lm.update({
            "n_filings_scored": int(len(lm_scored)),
            "mean_tone": float(lm_scored["lm_sentiment"].mean()),
            "marginal_ic_vs_combined": m,
            "ic_combined_plus_lm": float(ev.compute_ic(lm_pred).mean()),
        })
        # compare to the best single alt source's marginal IC
        ps = s4.get("per_source_marginal_ic", {})
        lm["per_source_for_comparison"] = {k: v["mean"] for k, v in ps.items()}
        print(f"  LM marginal IC vs combined: {m['mean']:+.4f} (p={m['p_value']:.3f})", flush=True)
    else:
        print("lm_sentiment.parquet not ready — skipping LM baseline for now", flush=True)
    results["loughran_mcdonald"] = lm

    # ------------------------------------------------------- regime --
    reg = an.regime_analysis(preds)
    results["regime"] = reg.to_dict(orient="records")
    print("regime analysis done", flush=True)

    # ------------------------------------------------------- sector --
    sec_comb = an.sector_ic(preds["combined_lgbm"], matrix)
    sec_trad = an.sector_ic(preds["trad_lgbm"], matrix)
    results["sector_combined"] = sec_comb.to_dict(orient="records")
    results["sector_trad"] = sec_trad.to_dict(orient="records")
    print("sector analysis done", flush=True)

    # --------------------------------------------------- turnover --
    results["turnover_decomposition"] = an.turnover_decomposition(
        preds["combined_lgbm"], preds["trad_lgbm"])
    print("turnover decomposition done", flush=True)

    # -------------------------------------------------------- charts --
    print("generating charts ...", flush=True)
    ics = {lb: ev.compute_ic(preds[lb]) for lb in LABELS}
    saved = []

    saved.append(plots.universe_comparison({
        "sp500": 0.010,
        "r2000_trad": float(ics["trad_lgbm"].mean()),
        "r2000_alt": float(ics["alt_lgbm"].mean()),
        "r2000_combined": float(ics["combined_lgbm"].mean()),
    }))

    ps = s4.get("per_source_marginal_ic", {})
    if ps:
        block_marg = s4["marginal_ic"]["combined_vs_trad_lgbm"]["mean"]
        saved.append(plots.marginal_ic_attribution(ps, block_marg))

    # equity curves
    def _curve(path):
        if not path.exists():
            return None
        d = pd.read_parquet(path)["net_return"]
        return 100 * (1 + d).cumprod()
    curves = {
        "Combined LightGBM (net)": _curve(DATA / "portfolio_combined_lgbm.parquet"),
        "Traditional LightGBM (net)": _curve(DATA / "portfolio_trad_lgbm.parquet"),
        "R2000 EW benchmark (net)": _curve(DATA / "portfolio_r2000_ew.parquet"),
        "SPY": pf.spy_curve(start=s4["oos_start"]),
    }
    saved.append(plots.equity_curves(curves))

    shap_path = DATA / "shap_combined_lgbm.parquet"
    if shap_path.exists():
        shap_df = pd.read_parquet(shap_path)
        saved.append(plots.shap_top20(shap_df, alt))
        saved.append(plots.feature_stability(shap_df, alt))
    saved.append(plots.ic_time_series(ics["trad_lgbm"], ics["combined_lgbm"]))
    saved.append(plots.coverage_by_source())

    results["charts"] = [p.name for p in saved]
    (DATA / "session5_results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"\nsaved session5_results.json and {len(saved)} charts", flush=True)


if __name__ == "__main__":
    main()
