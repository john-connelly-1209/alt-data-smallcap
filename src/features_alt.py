"""Alternative-data features: Wikipedia attention, Google Trends, USPTO patents.

Nine features from the three free sources collected in Session 2, sampled onto
the monthly universe grid. EDGAR LLM scores are a funded stretch goal; the
block at the bottom picks them up automatically if the score parquets ever
appear and is skipped otherwise.

Leak safety is the main subtlety here. All three sources are public the moment
they exist, so no reporting lag applies — but the *sampling* must still not
reach past the month-end:

  * Wikipedia is daily; trailing windows use days <= month-end.
  * Google Trends is weekly and indexed by week START. A week containing the
    month-end runs several days past it, so weeks are re-indexed by week END
    and only weeks that CLOSED on or before the month-end are used.
  * Patents use grant_date, which is the public date.

Missing values are left NaN here; the shared preprocessing in features.py
winsorizes, cross-sectionally ranks and median-fills them, so a stock with no
Wikipedia article contributes rank 0.5 rather than a fabricated zero.

Binary features are the one deviation from that protocol: percentile-ranking a
0/1 flag is meaningless, so `wiki_spike`, `gtrends_spike` and `patents_any`
stay on their native scale and are filled with 0.5 when unknown. That keeps
three states distinguishable — no spike (0), spike (1), no data (0.5) —
instead of asserting "no spike" for every uncovered stock.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
from data_gtrends import load_gtrends  # noqa: E402

ALT_FEATURES: dict[str, list[str]] = {
    "wikipedia": ["wiki_views_30d", "wiki_spike", "wiki_change"],
    "gtrends": ["gtrends_4w", "gtrends_spike", "gtrends_change"],
    "patents": ["patents_12m", "patents_delta", "patents_any"],
}
ALL_ALT_FEATURES = [f for feats in ALT_FEATURES.values() for f in feats]

# Flags stay on their native 0/1 scale; see module docstring.
BINARY_FEATURES = {"wiki_spike", "gtrends_spike", "patents_any"}

SPIKE_MULTIPLE = 2.0  # "spike" = latest short window > 2x its trailing baseline

EDGAR_SENTIMENT_PATH = DATA_DIR / "edgar_sentiment_scores.parquet"
EDGAR_ACCOUNTING_PATH = DATA_DIR / "edgar_accounting_scores.parquet"


def _asof_sample(wide: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Latest available row on or before each grid date, per ticker.

    reindex(method='ffill') rather than a plain reindex: the grid is calendar
    month-ends while the sources are daily/weekly, so an exact-date lookup
    would miss whenever a month-end falls on a gap (weekend, missing week).
    """
    return wide.sort_index().reindex(dates, method="ffill")


# ===========================================================================
# Wikipedia
# ===========================================================================
def wikipedia_features(dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    path = DATA_DIR / "wiki_pageviews.parquet"
    if not path.exists():
        print("wiki_pageviews.parquet missing — Wikipedia features skipped", flush=True)
        return {}
    df = pd.read_parquet(path)
    wide = df.pivot_table(index="date", columns="ticker", values="pageviews", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)

    # Reindex to a dense daily calendar so rolling windows are true 7/30-day
    # windows rather than 7/30 *observations*. The API omits zero-view days,
    # so gaps inside a series are real zeros -- but days outside a series'
    # observed span are "article did not exist yet", which must stay NaN or a
    # newly created article looks like an enormous attention spike.
    cal = pd.date_range(wide.index.min(), max(wide.index.max(), dates.max()), freq="D")
    wide = wide.reindex(cal)
    obs = wide.notna()
    inside = obs.cummax() & obs[::-1].cummax()[::-1]
    wide = wide.where(~inside | obs, 0.0).where(inside)

    mean_30 = wide.rolling(30, min_periods=10).mean()
    mean_7 = wide.rolling(7, min_periods=3).mean()

    feats: dict[str, pd.DataFrame] = {}
    feats["wiki_views_30d"] = _asof_sample(mean_30, dates)
    spike = (mean_7 > SPIKE_MULTIPLE * mean_30).where(mean_30.notna() & (mean_30 > 0))
    feats["wiki_spike"] = _asof_sample(spike.astype(float), dates)
    m30_monthly = feats["wiki_views_30d"]
    feats["wiki_change"] = m30_monthly / m30_monthly.shift(1).replace(0, np.nan) - 1
    return feats


# ===========================================================================
# Google Trends
# ===========================================================================
def gtrends_features(dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    if not (DATA_DIR / "gtrends.parquet").exists():
        print("gtrends.parquet missing — Google Trends features skipped", flush=True)
        return {}
    # load_gtrends applies the density floor: series that are non-zero in only a
    # handful of weeks are dropped so they become NaN (median-filled) rather
    # than feeding a spike feature that fires on isolated blips.
    df = load_gtrends()
    wide = df.pivot_table(index="date", columns="ticker", values="search_interest", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    # Google indexes each observation by week START; the week is only complete
    # (and only public) 6 days later. Re-index by week end so the as-of sample
    # cannot pick up a week that extends past the month-end.
    wide.index = wide.index + pd.Timedelta(days=6)

    mean_4w = wide.rolling(4, min_periods=2).mean()
    feats: dict[str, pd.DataFrame] = {}
    feats["gtrends_4w"] = _asof_sample(mean_4w, dates)
    # spike compares the latest completed week against the trailing 4w mean,
    # which includes it; shift the baseline so the comparison is against prior
    # weeks only, otherwise a single spike partly inflates its own baseline.
    base = wide.rolling(4, min_periods=2).mean().shift(1)
    spike = (wide > SPIKE_MULTIPLE * base).where(base.notna() & (base > 0))
    feats["gtrends_spike"] = _asof_sample(spike.astype(float), dates)
    q = feats["gtrends_4w"]
    feats["gtrends_change"] = q - q.shift(3)  # quarter-over-quarter, in index points
    return feats


# ===========================================================================
# USPTO patents
# ===========================================================================
def patent_features(dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    path = DATA_DIR / "patents.parquet"
    if not path.exists():
        print("patents.parquet missing — patent features skipped", flush=True)
        return {}
    pt = pd.read_parquet(path)
    pt["grant_date"] = pd.to_datetime(pt["grant_date"])
    pt = pt.drop_duplicates(["ticker", "patent_id"])  # PatentsView repeats grants

    # Daily grant counts -> wide, then trailing sums. Counting from raw grant
    # dates (not the pre-aggregated quarters) keeps the 12m/3m windows aligned
    # to the month-end grid instead of to calendar quarters.
    daily = pt.groupby(["grant_date", "ticker"]).size().unstack(fill_value=0)
    cal = pd.date_range(min(daily.index.min(), dates.min()), dates.max(), freq="D")
    daily = daily.reindex(cal, fill_value=0)

    sum_365 = daily.rolling(365, min_periods=1).sum()
    sum_90 = daily.rolling(90, min_periods=1).sum()

    feats: dict[str, pd.DataFrame] = {}
    feats["patents_12m"] = _asof_sample(sum_365, dates)
    q_now = _asof_sample(sum_90, dates)
    feats["patents_delta"] = q_now - q_now.shift(3)
    feats["patents_any"] = (q_now > 0).astype(float)
    return feats


# ===========================================================================
# EDGAR (stretch goal — loaded only if the funded scoring run has produced them)
# ===========================================================================
def edgar_available() -> bool:
    return EDGAR_SENTIMENT_PATH.exists() and EDGAR_ACCOUNTING_PATH.exists()


def edgar_features(dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """10 LLM-derived features, present only once the Batch API run is funded."""
    if not edgar_available():
        print(
            "EDGAR scores not found — skipping EDGAR features. "
            "Run the LLM scoring stretch goal to add them.",
            flush=True,
        )
        return {}

    sent = pd.read_parquet(EDGAR_SENTIMENT_PATH)
    acct = pd.read_parquet(EDGAR_ACCOUNTING_PATH)
    feats: dict[str, pd.DataFrame] = {}
    # Filings are point-in-time public at filing_date, so a plain as-of sample
    # onto the grid is leak-safe.
    for src, cols in (
        (sent, ["edgar_sentiment", "edgar_guidance", "edgar_confidence", "edgar_risk"]),
        (acct, ["edgar_accruals_quality", "edgar_cash_conversion", "edgar_aggressive"]),
    ):
        src = src.copy()
        src["filing_date"] = pd.to_datetime(src["filing_date"])
        for c in cols:
            if c not in src.columns:
                continue
            wide = src.pivot_table(index="filing_date", columns="ticker", values=c, aggfunc="last")
            feats[c] = _asof_sample(wide, dates)

    if all(k in feats for k in ("edgar_sentiment", "edgar_guidance", "edgar_confidence", "edgar_risk")):
        comp = sum(feats[k] for k in ("edgar_sentiment", "edgar_guidance", "edgar_confidence", "edgar_risk")) / 4
        feats["edgar_sentiment_composite"] = comp
        feats["edgar_sentiment_delta"] = comp - comp.shift(3)
    if all(k in feats for k in ("edgar_accruals_quality", "edgar_cash_conversion")):
        qual = (feats["edgar_accruals_quality"] + feats["edgar_cash_conversion"]) / 2
        feats["edgar_accounting_delta"] = qual - qual.shift(3)
    return feats


# ===========================================================================
# Driver
# ===========================================================================
def build_alt_features(dates: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """All available alt-data features as {name: wide (date x ticker)}."""
    feats: dict[str, pd.DataFrame] = {}
    feats.update(wikipedia_features(dates))
    feats.update(gtrends_features(dates))
    feats.update(patent_features(dates))
    feats.update(edgar_features(dates))
    return feats, list(feats)


if __name__ == "__main__":
    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    grid = pd.DatetimeIndex(sorted(uni["date"].unique()))
    f, names = build_alt_features(grid)
    print(f"\n{len(names)} alt features on a {len(grid)}-month grid:")
    for n in names:
        w = f[n]
        print(f"  {n:28} coverage {w.notna().mean().mean():5.1%}  "
              f"tickers {int((w.notna().sum() > 0).sum()):4d}")
