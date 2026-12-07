"""Portfolio construction from model predictions (ported from project 3).

build_ml_portfolio() forms an equal-weight portfolio of the top-ranked stocks each
month, holds them for the following month with intra-month buy-and-hold drift, and
marks daily performance from actual (cached) adjusted-close prices. Monthly
turnover is measured and costs are charged on the notional traded at each
rebalance.

Two changes from project 3:

  * **25 bps per side, not 10.** Small-cap spreads are wider; the brief mandates
    this. Gross-to-net decay is correspondingly larger and both are reported.
  * **The benchmark is an equal-weight Russell 2000**, built from the Session 1
    universe panel, replacing project 3's four-factor composite (which came from
    the S&P 500-only factor-portfolio repo). SPY is not in this project's price
    matrix -- see spy_curve() for how to add it in Session 5.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COST_BPS = 25           # per side, in basis points -- small-cap, not project 3's 10
MONTHS_PER_YEAR = 12


def load_prices() -> pd.DataFrame:
    px = pd.read_parquet(DATA_DIR / "prices_r2000.parquet")
    px.index = pd.to_datetime(px.index)
    return px.sort_index()


# --------------------------------------------------------------------------- #
# Core simulation shared by ML and benchmark portfolios
# --------------------------------------------------------------------------- #
def _simulate(selections: dict, prices: pd.DataFrame, cost_bps: int = COST_BPS) -> dict:
    """Simulate an equal-weight, monthly-rebalanced, buy-and-hold portfolio.

    ``selections``: {formation_date -> list of tickers held for the next month}.
    Returns daily gross/net returns, per-rebalance one-way turnover, and monthly
    aggregates. Costs (cost_bps each way) are charged on the traded notional at
    each rebalance and deducted from the net return on the first holding day.
    """
    form_dates = sorted(selections)
    days = prices.index
    gross_parts, net_parts = [], []
    turnover = OrderedDict()
    prev_w = pd.Series(dtype=float)     # drifted weights carried from prior month

    for i, form in enumerate(form_dates):
        held = [t for t in selections[form] if t in prices.columns]
        end = form_dates[i + 1] if i + 1 < len(form_dates) else days[-1]
        window = days[(days > form) & (days <= end)]
        if len(window) == 0 or not held:
            continue

        sub = prices.loc[[form, *window], held]
        base = sub.iloc[0]
        held_valid = base.dropna().index
        if len(held_valid) == 0:
            continue
        norm = sub[held_valid].divide(base[held_valid])     # P_t / P_form per name
        value = norm.mean(axis=1)                           # equal-weight buy-and-hold
        gross = value.pct_change().dropna()

        # turnover & cost vs the drifted weights of the previous month
        new_w = pd.Series(1.0 / len(held_valid), index=held_valid)
        idx = new_w.index.union(prev_w.index)
        dw = new_w.reindex(idx).fillna(0) - prev_w.reindex(idx).fillna(0)
        two_way = float(dw.abs().sum())                     # buys + sells
        turnover[form] = 0.5 * two_way                      # one-way turnover
        cost = (cost_bps / 1e4) * two_way

        net = gross.copy()
        net.iloc[0] -= cost
        gross_parts.append(gross)
        net_parts.append(net)

        end_val = norm.iloc[-1]                             # drift weights to month end
        prev_w = (end_val / end_val.sum())

    daily = pd.DataFrame({
        "gross_return": pd.concat(gross_parts),
        "net_return": pd.concat(net_parts),
    }).sort_index()

    monthly_gross = (1 + daily["gross_return"]).resample("ME").prod() - 1
    monthly_net = (1 + daily["net_return"]).resample("ME").prod() - 1
    return {
        "daily": daily,
        "turnover": pd.Series(turnover, name="turnover"),
        "monthly_gross": monthly_gross,
        "monthly_net": monthly_net,
    }


def _perf(monthly: pd.Series) -> dict:
    r = monthly.dropna()
    mu, sd = r.mean(), r.std(ddof=1)
    dn = r[r < 0].std(ddof=1)
    curve = (1 + r).cumprod()
    return {
        "ann_return": float((1 + mu) ** MONTHS_PER_YEAR - 1),
        "ann_vol": float(sd * np.sqrt(MONTHS_PER_YEAR)),
        "sharpe": float(mu / sd * np.sqrt(MONTHS_PER_YEAR)) if sd else np.nan,
        "sortino": float(mu / dn * np.sqrt(MONTHS_PER_YEAR)) if dn else np.nan,
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
    }


# --------------------------------------------------------------------------- #
# ML portfolio
# --------------------------------------------------------------------------- #
def build_ml_portfolio(
    predictions_df: pd.DataFrame, prices: pd.DataFrame | None = None,
    top_pct: float = 0.1, cost_bps: int = COST_BPS,
) -> dict:
    """Equal-weight the top ``top_pct`` of predicted ranks each month."""
    if prices is None:
        prices = load_prices()
    selections = {}
    for date, g in predictions_df.groupby("date"):
        g = g.dropna(subset=["predicted_rank"])
        if len(g) < 10:
            continue
        k = max(1, int(round(len(g) * top_pct)))
        selections[pd.Timestamp(date)] = (
            g.nlargest(k, "predicted_rank")["ticker"].tolist()
        )
    sim = _simulate(selections, prices, cost_bps)
    sim["stats_gross"] = _perf(sim["monthly_gross"])
    sim["stats_net"] = _perf(sim["monthly_net"])
    sim["monthly_turnover_mean"] = float(sim["turnover"].mean())
    sim["top_pct"] = top_pct
    return sim


# --------------------------------------------------------------------------- #
# Benchmarks
# --------------------------------------------------------------------------- #
def build_r2000_benchmark(
    prices: pd.DataFrame | None = None, cost_bps: int = COST_BPS,
    start: str | None = None, end: str | None = None,
) -> dict:
    """Equal-weight Russell 2000: hold every in-universe name, rebalanced monthly.

    This is the honest benchmark for the ML portfolios -- same universe, same
    rebalance dates, same cost model, no selection. Its turnover is just
    universe churn (entries/exits), so it should be far below any ML config's.
    """
    if prices is None:
        prices = load_prices()
    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    uni = uni[uni["in_universe"]].copy()
    uni["date"] = pd.to_datetime(uni["date"])
    if start:
        uni = uni[uni["date"] >= start]
    if end:
        uni = uni[uni["date"] <= end]

    selections = {
        pd.Timestamp(d): g["ticker"].tolist() for d, g in uni.groupby("date")
    }
    sim = _simulate(selections, prices, cost_bps)
    sim["stats_gross"] = _perf(sim["monthly_gross"])
    sim["stats_net"] = _perf(sim["monthly_net"])
    sim["monthly_turnover_mean"] = float(sim["turnover"].mean())
    return sim


def spy_curve(start: str | None = None, end: str | None = None) -> pd.Series | None:
    """SPY index for chart comparison, base 100.

    SPY is not in this project's price matrix (which holds universe members
    only), so it is cached separately by scripts/pull_spy.py. Returns None if
    that cache does not exist rather than failing the caller -- the SPY line is
    presentational, not part of any metric.
    """
    path = DATA_DIR / "spy.parquet"
    if not path.exists():
        return None
    spy = pd.read_parquet(path)["close"].dropna()
    spy.index = pd.to_datetime(spy.index)
    if start:
        spy = spy[spy.index >= start]
    if end:
        spy = spy[spy.index <= end]
    return spy / spy.iloc[0] * 100 if len(spy) else None


def indexed_curve(daily_returns: pd.Series, start_value: float = 100.0) -> pd.Series:
    """Cumulative index (base 100) from a daily return series."""
    return start_value * (1 + daily_returns).cumprod()
