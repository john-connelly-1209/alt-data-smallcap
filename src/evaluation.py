"""Core evaluation metrics for out-of-sample predictions (Session 2).

All functions take the predictions dataframe produced by walk_forward.py:
    columns = date, ticker, predicted_rank, realized_rank, realized_return

Monthly quantities are annualised with a factor of 12 (monthly rebalancing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MONTHS_PER_YEAR = 12


def compute_ic(predictions_df: pd.DataFrame) -> pd.Series:
    """Spearman rank IC between predicted and realized ranks, per month."""
    def _ic(g: pd.DataFrame) -> float:
        g = g.dropna(subset=["predicted_rank", "realized_rank"])
        if len(g) < 5:
            return np.nan
        return spearmanr(g["predicted_rank"], g["realized_rank"]).correlation

    ic = predictions_df.groupby("date", group_keys=True).apply(_ic, include_groups=False)
    ic.name = "ic"
    return ic.dropna()


def compute_icir(ic_series: pd.Series) -> float:
    """Information Coefficient Information Ratio = mean(IC) / std(IC)."""
    ic = ic_series.dropna()
    sd = ic.std(ddof=1)
    return float(ic.mean() / sd) if sd and not np.isnan(sd) else np.nan


def _decile_returns(predictions_df: pd.DataFrame, top_pct: float):
    """Per-month mean realized return of the top and bottom predicted buckets."""
    top, bot = {}, {}
    for date, g in predictions_df.groupby("date"):
        g = g.dropna(subset=["predicted_rank", "realized_return"])
        n = len(g)
        if n < 10:
            continue
        k = max(1, int(round(n * top_pct)))
        ordered = g.sort_values("predicted_rank")
        bot[date] = ordered["realized_return"].iloc[:k].mean()
        top[date] = ordered["realized_return"].iloc[-k:].mean()
    return pd.Series(top).sort_index(), pd.Series(bot).sort_index()


def compute_long_short_spread(predictions_df: pd.DataFrame, top_pct: float = 0.1) -> dict:
    """Return of top decile minus bottom decile, per month and annualised."""
    top, bot = _decile_returns(predictions_df, top_pct)
    spread = (top - bot).dropna()
    ann = spread.mean() * MONTHS_PER_YEAR
    tstat = (spread.mean() / spread.std(ddof=1) * np.sqrt(len(spread))
             if spread.std(ddof=1) else np.nan)
    return {
        "monthly_mean": float(spread.mean()),
        "annualized": float(ann),
        "monthly_std": float(spread.std(ddof=1)),
        "t_stat": float(tstat),
        "n_months": int(len(spread)),
        "spread_series": spread,
    }


def _perf_stats(monthly: pd.Series) -> dict:
    """Sharpe, Sortino, max drawdown and annualised return for a monthly series."""
    r = monthly.dropna()
    mu, sd = r.mean(), r.std(ddof=1)
    downside = r[r < 0].std(ddof=1)
    sharpe = mu / sd * np.sqrt(MONTHS_PER_YEAR) if sd else np.nan
    sortino = mu / downside * np.sqrt(MONTHS_PER_YEAR) if downside else np.nan
    curve = (1 + r).cumprod()
    max_dd = (curve / curve.cummax() - 1).min()
    ann_ret = (1 + mu) ** MONTHS_PER_YEAR - 1
    ann_vol = sd * np.sqrt(MONTHS_PER_YEAR)
    return {
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_dd),
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "n_months": int(len(r)),
    }


def compute_portfolio_sharpe(predictions_df: pd.DataFrame, top_pct: float = 0.1) -> dict:
    """Equal-weight the top predicted bucket each month; report risk-adjusted stats."""
    top, _ = _decile_returns(predictions_df, top_pct)
    stats = _perf_stats(top)
    stats["monthly_returns"] = top
    return stats


# --------------------------------------------------------------------------- #
# SHAP feature importance and stability (Session 3)
# --------------------------------------------------------------------------- #
def compute_shap_importance(model, X_test) -> pd.Series:
    """Mean |SHAP value| per feature for a fitted tree model on ``X_test``.

    Uses shap.TreeExplainer. ``model`` may be our LightGBMModel wrapper (which
    exposes ``shap_importance``) or a raw fitted LightGBM/tree estimator.
    """
    if hasattr(model, "shap_importance"):
        return model.shap_importance(X_test).sort_values(ascending=False)

    import shap
    booster = getattr(model, "model", model)
    names = list(X_test.columns) if isinstance(X_test, pd.DataFrame) else None
    X = X_test.to_numpy() if isinstance(X_test, pd.DataFrame) else np.asarray(X_test)
    sv = shap.TreeExplainer(booster).shap_values(X)
    imp = np.abs(sv).mean(axis=0)
    return pd.Series(imp, index=names).sort_values(ascending=False)


def compute_marginal_ic(combined_preds: pd.DataFrame, base_preds: pd.DataFrame) -> dict:
    """Paired per-month IC difference between two configurations.

    marginal_ic = IC(combined) - IC(base), month by month. The pairing matters:
    both models predict the same months on the same universe, so a paired
    t-test on the differences removes the (large) common month-to-month
    variation in IC and is far more powerful than comparing two mean ICs.

    Note the power limitation the brief flags: with ~60 monthly observations a
    true marginal IC of 0.01 against a monthly IC std of ~0.08 gives roughly a
    1-in-6 chance of reaching p < 0.10. A null result here is weak evidence of
    absence, not evidence of no effect.
    """
    from scipy import stats

    ic_c = compute_ic(combined_preds)
    ic_b = compute_ic(base_preds)
    common = ic_c.index.intersection(ic_b.index)
    diff = (ic_c.reindex(common) - ic_b.reindex(common)).dropna()
    if len(diff) < 2:
        return {"mean": np.nan, "std": np.nan, "t_stat": np.nan,
                "p_value": np.nan, "n_months": len(diff), "series": diff}
    t, p = stats.ttest_1samp(diff, 0.0)
    return {
        "mean": float(diff.mean()),
        "std": float(diff.std(ddof=1)),
        "t_stat": float(t),
        "p_value": float(p),
        "n_months": int(len(diff)),
        "ic_combined": float(ic_c.reindex(common).mean()),
        "ic_base": float(ic_b.reindex(common).mean()),
        "series": diff,
    }


def shap_block_share(shap_by_window: pd.DataFrame, alt_features: list[str]) -> dict:
    """Fraction of total mean|SHAP| importance carried by the alt-data block.

    The brief's read: <5% means alt data is negligible, >15% means meaningful.
    """
    mean_imp = shap_by_window.mean(axis=1)
    total = float(mean_imp.sum())
    alt = float(mean_imp.reindex([f for f in alt_features if f in mean_imp.index]).sum())
    per_feature = mean_imp.sort_values(ascending=False)
    return {
        "alt_share": alt / total if total else np.nan,
        "alt_importance": alt,
        "total_importance": total,
        "per_feature": per_feature,
    }


def compute_feature_stability(shap_importances_by_window) -> float:
    """Average Spearman rank correlation of SHAP importances between adjacent windows.

    ``shap_importances_by_window``: DataFrame (index=feature, columns=window) or a
    dict {window: Series}. Above 0.6 = stable; below 0.3 = fitting noise.
    """
    if isinstance(shap_importances_by_window, dict):
        df = pd.DataFrame(shap_importances_by_window)
    else:
        df = shap_importances_by_window
    cols = list(df.columns)
    corrs = []
    for a, b in zip(cols[:-1], cols[1:]):
        pair = df[[a, b]].dropna()
        if len(pair) >= 5:
            c = spearmanr(pair[a], pair[b]).correlation
            if not np.isnan(c):
                corrs.append(c)
    return float(np.mean(corrs)) if corrs else np.nan
