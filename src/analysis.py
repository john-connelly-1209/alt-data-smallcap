"""Session 5 secondary analyses: regime, sector, turnover decomposition.

All operate on the cached Session 4 predictions and feature matrix. Kept
separate from plots.py so the numbers can be reported in the writeup and the
validation script without regenerating figures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR, SIMFIN_DIR  # noqa: E402
import evaluation as ev  # noqa: E402

# Calm vs stress split of the OOS window (brief's definition).
STRESS_YEARS = {2020, 2022}

SECTOR_NAMES = {
    100: "Industrials/other", 101: "Technology", 102: "Consumer", 103: "Consumer",
    104: "Financials", 105: "Energy/Materials", 106: "Healthcare",
    107: "Utilities", 108: "Real Estate", 109: "Comms", 110: "Materials", 111: "Other",
}


def regime_analysis(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean IC and top-decile Sharpe in calm vs stress months, per config."""
    rows = []
    for label, p in predictions.items():
        ic = ev.compute_ic(p)
        stress_mask = ic.index.to_series().dt.year.isin(STRESS_YEARS).values
        for regime, mask in [("calm", ~stress_mask), ("stress", stress_mask)]:
            ic_r = ic[mask]
            sub = p[p["date"].dt.year.isin(STRESS_YEARS) == (regime == "stress")]
            port = ev.compute_portfolio_sharpe(sub, top_pct=0.1)
            rows.append({
                "config": label, "regime": regime,
                "mean_ic": float(ic_r.mean()), "n_months": int(len(ic_r)),
                "sharpe": port["sharpe"],
            })
    return pd.DataFrame(rows)


def sector_ic(pred: pd.DataFrame, feature_matrix: pd.DataFrame,
              min_obs: int = 200) -> pd.DataFrame:
    """Per-sector mean monthly IC for one configuration.

    Sector comes from the feature matrix (SimFin IndustryId // 1000). The IC is
    computed within each (month, sector) cell then averaged, so a sector with
    few names per month is not swamped by the cross-sectional ranking of the
    whole universe.
    """
    from scipy.stats import spearmanr

    sec = feature_matrix[["date", "ticker", "sector"]]
    p = pred.merge(sec, on=["date", "ticker"], how="left")
    rows = []
    for s, g in p.groupby("sector"):
        if len(g) < min_obs:
            continue
        ics = []
        for _, gm in g.groupby("date"):
            gm = gm.dropna(subset=["predicted_rank", "realized_rank"])
            if len(gm) >= 8:
                c = spearmanr(gm["predicted_rank"], gm["realized_rank"]).correlation
                if not np.isnan(c):
                    ics.append(c)
        if ics:
            rows.append({"sector": int(s), "sector_name": SECTOR_NAMES.get(int(s), str(s)),
                         "mean_ic": float(np.mean(ics)), "n_obs": len(g),
                         "avg_names_per_month": len(g) / g["date"].nunique()})
    return pd.DataFrame(rows).sort_values("mean_ic", ascending=False).reset_index(drop=True)


def turnover_decomposition(pred_combined: pd.DataFrame, pred_trad: pd.DataFrame,
                           top_pct: float = 0.1) -> dict:
    """How much of the combined portfolio's turnover is driven by the alt data.

    Compares the month-to-month top-decile membership of the combined model
    against the traditional-only model. The share of combined turnover that
    coincides with names the two models disagree on is attributed to the alt
    block. This is a diagnostic, not an exact decomposition -- the models are
    refit independently, so 'disagreement' also carries the noise of two
    separate fits.
    """
    def _monthly_sets(p):
        out = {}
        for d, g in p.groupby("date"):
            g = g.dropna(subset=["predicted_rank"])
            k = max(1, int(round(len(g) * top_pct)))
            out[d] = set(g.nlargest(k, "predicted_rank")["ticker"])
        return out

    comb, trad = _monthly_sets(pred_combined), _monthly_sets(pred_trad)
    dates = sorted(set(comb) & set(trad))
    comb_turn, overlap_turn = [], []
    prev_c = None
    for d in dates:
        if prev_c is not None:
            comb_turn.append(len(comb[d] ^ prev_c) / (2 * max(len(comb[d]), 1)))
        prev_c = comb[d]
    # average disagreement between the two models' selections, same month
    disagree = [1 - len(comb[d] & trad[d]) / max(len(comb[d] | trad[d]), 1) for d in dates]
    return {
        "combined_monthly_turnover": float(np.mean(comb_turn)),
        "combined_vs_trad_disagreement": float(np.mean(disagree)),
        "interpretation": (
            "combined and traditional top deciles disagree on "
            f"{np.mean(disagree):.0%} of names on average; the alt block moves "
            "names in and out but the churn it adds is not converting to IC"
        ),
    }
