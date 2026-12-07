"""Equity data layer: prices, volume, shares outstanding, fundamentals.

Primary price source: SimFin bulk daily share prices (us-shareprices-daily),
which covers ~6,300 US tickers INCLUDING delisted names — unlike yfinance,
which purges all history at delisting. This is what makes the small-cap
universe (heavy delisting churn) survivorship-safe.

Key properties of the SimFin price file:
- Date range starts 2016-09-01, so the first universe screen is September
  2016 rather than the Russell June 2016 reconstitution (documented 3-month
  shift; screens are June-dated from 2017 on).
- "Adj. Close" is split- and dividend-adjusted (use for returns).
- "Close" is raw (use with Shares Outstanding for market cap, and with
  Volume for dollar volume).
- Delisted tickers carry a `_delisted`/`_old` suffix when the symbol was
  later reused; the SimFin ticker string is the canonical ID throughout this
  project.

yfinance data pulled into data/price_chunks/ is retained only as a
cross-check (it has no delisted coverage).

Delisting note: prices simply stop at the delisting date. Downstream return
calculations treat the delisting month as a -100% return (conservative
choice, documented in the writeup).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SIMFIN_DIR = DATA_DIR / "simfin"

START_DATE = "2016-09-01"
END_DATE = "2024-12-31"

def load_price_matrices(refresh: bool = False, trim: bool = True):
    """Wide (date x ticker) matrices from the SimFin daily share prices file.

    Returns dict with keys: adj_close, close, volume, shares — each a
    DataFrame indexed by trading date, columns = SimFin tickers. With
    trim=True (default) the index is restricted to START_DATE..END_DATE;
    trim=False keeps the full file range (needed by the shares repair, which
    anchors on the most recent data).
    """
    cache = DATA_DIR / "simfin_daily_long.parquet"
    if cache.exists() and not refresh:
        long = pd.read_parquet(cache)
    else:
        long = pd.read_csv(
            SIMFIN_DIR / "us-shareprices-daily.csv",
            sep=";",
            usecols=["Ticker", "Date", "Close", "Adj. Close", "Volume", "Shares Outstanding"],
            parse_dates=["Date"],
        )
        long = long.rename(
            columns={
                "Ticker": "ticker",
                "Date": "date",
                "Close": "close",
                "Adj. Close": "adj_close",
                "Volume": "volume",
                "Shares Outstanding": "shares",
            }
        )
        long.to_parquet(cache, compression="snappy", index=False)

    mats = {}
    for col in ["adj_close", "close", "volume", "shares"]:
        wide = long.pivot_table(index="date", columns="ticker", values=col, aggfunc="last")
        if trim:
            wide = wide.loc[START_DATE:END_DATE]
        mats[col] = wide
    return mats


def load_corrected_shares(apply_scale_fix: bool = True) -> pd.DataFrame:
    """Daily shares outstanding with SimFin data errors repaired.

    SimFin's daily Shares Outstanding column has step errors that can persist
    for years: unit/share-class garbage (Ford at ~70M shares through 2016,
    AEP at 13.5M, AYI at ~1000x for a few months in 2024) and scale switches
    where the column flips between historical-actual and split-adjusted
    counts (KLAC: 156M early, 1.56B after its 10:1 split, against a price
    series that is back-adjusted throughout).

    Repair uses the invariant that `shares * close / adj_close` ("adjusted
    share count") is smooth over time: price moves cancel (close and
    adj_close move together) and splits cancel (shares scale exactly as
    close drops), so any >2.5x one-day step is a data-error boundary, not a
    market event. We splice all segments to continuity, anchored on each
    ticker's MOST RECENT observation in the full file (through 2026), where
    the feed reflects verified current values — then trim to the project
    window. The resulting shares are consistent with the (split-adjusted)
    close column, so `close x shares` is a correct market cap everywhere.

    Known residuals, accepted and documented: genuine >2.5x overnight
    dilutions (deSPAC mergers) are treated as data errors, inflating the
    pre-merger cap of shell companies; tickers whose shares are wrong for
    their entire history have no anchor to repair from.
    """
    mats = load_price_matrices(trim=False)
    close = mats["close"].where(mats["close"] > 0).ffill()
    adj = mats["adj_close"].where(mats["adj_close"] > 0).ffill()
    shares = mats["shares"].where(mats["shares"] > 0).ffill()

    sadj = np.log(shares * close / adj)
    jumps = sadj.diff()
    breaks = jumps.abs() > np.log(2.5)
    offsets = jumps.where(breaks, 0.0).fillna(0.0).cumsum()
    # end-anchor: last segment keeps its original values, earlier segments
    # are rescaled across each break
    end_offset = offsets.apply(lambda c: c[c.notna()].iloc[-1] if c.notna().any() else 0.0)
    corrected_log = sadj - offsets + end_offset
    corrected = np.exp(corrected_log) * adj / close

    n_breaks = int(breaks.sum().sum())
    n_moved = int((end_offset.abs() > np.log(2)).sum())
    print(
        f"shares repair: {n_breaks:,} discontinuities spliced across "
        f"{int((breaks.sum() > 0).sum())} tickers; {n_moved} tickers re-leveled >2x at the start",
        flush=True,
    )

    # constant-level fixes arbitrated against yfinance current shares
    # outstanding (share-class gaps etc.; see scripts/fix_share_scales.py)
    fix_file = DATA_DIR / "shares_scale_fix.json"
    if apply_scale_fix and fix_file.exists():
        import json

        fixes = json.loads(fix_file.read_text())["fixes"]
        for t, mult in fixes.items():
            if t in corrected.columns:
                corrected[t] = corrected[t] * mult
        print(f"shares repair: {len(fixes)} share-class level fixes applied", flush=True)

    return corrected.loc[START_DATE:END_DATE]


def save_universe_subset(mats: dict, universe: pd.DataFrame) -> list[str]:
    """Persist adjusted prices / volume for tickers that ever enter the universe."""
    members = sorted(set(universe.loc[universe["in_universe"], "ticker"]))
    cols = [t for t in members if t in mats["adj_close"].columns]
    mats["adj_close"][cols].to_parquet(DATA_DIR / "prices_r2000.parquet", compression="snappy")
    mats["volume"][cols].to_parquet(DATA_DIR / "volume_r2000.parquet", compression="snappy")
    return cols


def build_fundamentals(universe: pd.DataFrame) -> pd.DataFrame:
    """Merge SimFin income/balance/cashflow quarterlies for universe tickers."""
    members = set(universe.loc[universe["in_universe"], "ticker"])
    frames = {}
    for name in ["income", "balance", "cashflow"]:
        df = pd.read_csv(SIMFIN_DIR / f"us-{name}-quarterly.csv", sep=";")
        df = df[df["Ticker"].isin(members)]
        df["Report Date"] = pd.to_datetime(df["Report Date"], errors="coerce")
        df["Publish Date"] = pd.to_datetime(df["Publish Date"], errors="coerce")
        frames[name] = df
    keys = ["Ticker", "Fiscal Year", "Fiscal Period"]
    merged = frames["income"].merge(
        frames["balance"], on=keys, how="outer", suffixes=("", "_bal")
    ).merge(
        frames["cashflow"], on=keys, how="outer", suffixes=("", "_cf")
    )
    for col in ["Report Date", "Publish Date"]:
        for suf in ["_bal", "_cf"]:
            if col + suf in merged.columns:
                merged[col] = merged[col].fillna(merged[col + suf])
    merged = merged.sort_values(["Ticker", "Report Date"])
    merged.to_parquet(DATA_DIR / "fundamentals_r2000.parquet", compression="snappy", index=False)
    return merged
