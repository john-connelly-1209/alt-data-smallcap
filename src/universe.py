"""Russell 2000 membership approximation via a market-cap screen.

Methodology (documented simplification of the actual Russell reconstitution):
- At each reconstitution date, rank all US-listed SimFin tickers by market
  cap (raw close x shares outstanding) and take ranks 1001-3000. The real
  Russell uses float-adjusted cap with IPO/REIT/BDC rules; expect ~10-15%
  constituent divergence.
- Reconstitution dates: last trading day of September 2016 (SimFin prices
  begin 2016-09-01, so the June 2016 reconstitution is proxied 3 months
  late), then the last trading day on or before June 30 of 2017-2024.
- Membership is held fixed between reconstitutions.
- Liquidity filter: trailing 20-day average dollar volume > $1M at each
  month-end. Stocks below the threshold are flagged out for that month and
  re-enter if liquidity recovers.

Survivorship: SimFin retains full history for delisted tickers, so delisted
names rank and enter the universe normally until their delisting date.
"""

from __future__ import annotations

import pandas as pd

from data_equity import DATA_DIR, load_corrected_shares

RANK_LOW, RANK_HIGH = 1001, 3000
MIN_DOLLAR_VOLUME = 1_000_000
UNIVERSE_FILE = DATA_DIR / "universe.parquet"


def _screen_dates(index: pd.DatetimeIndex) -> dict[int, pd.Timestamp]:
    """Reconstitution date per screen year: Sep-2016, then June 2017-2024."""
    dates = {2016: index[index <= "2016-09-30"][-1]}
    for year in range(2017, 2025):
        dates[year] = index[index <= f"{year}-06-30"][-1]
    return dates


def build_screens(mats: dict, shares: pd.DataFrame) -> tuple[dict[int, list[str]], pd.DataFrame]:
    """Ranks 1001-3000 by market cap at each reconstitution date."""
    close_ff = mats["close"].ffill(limit=10)
    shares_ff = shares.ffill(limit=10)
    memberships: dict[int, list[str]] = {}
    diags = []
    for year, asof in _screen_dates(mats["close"].index).items():
        mcap = (close_ff.loc[asof] * shares_ff.loc[asof]).dropna()
        mcap = mcap[mcap > 0]
        ranked = mcap.rank(ascending=False, method="first")
        members = ranked[(ranked >= RANK_LOW) & (ranked <= RANK_HIGH)].index.tolist()
        memberships[year] = members
        diags.append(
            pd.DataFrame(
                {
                    "year": year,
                    "screen_date": asof,
                    "ticker": mcap.index,
                    "market_cap": mcap.values,
                    "cap_rank": ranked.values,
                }
            )
        )
        lo, hi = mcap[members].min(), mcap[members].max()
        print(
            f"screen {year} ({asof.date()}): {len(mcap)} ranked, {len(members)} members, "
            f"cap range [${lo / 1e6:,.0f}M .. ${hi / 1e6:,.0f}M]",
            flush=True,
        )
    return memberships, pd.concat(diags, ignore_index=True)


def build_universe(mats: dict) -> pd.DataFrame:
    """Monthly universe panel with liquidity filter.

    Output columns: date (month-end trading day), ticker, in_universe,
    market_cap, avg_dollar_volume.
    """
    shares = load_corrected_shares()
    memberships, diags = build_screens(mats, shares)
    diags.to_parquet(DATA_DIR / "june_screens.parquet", compression="snappy", index=False)

    close, volume = mats["close"], mats["volume"]
    close_ff = close.ffill(limit=10)
    shares_ff = shares.ffill(limit=10)
    dollar_vol_20d = (close * volume).rolling(20, min_periods=10).mean()

    idx = close.index
    month_ends = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).last().tolist()
    month_ends = [d for d in month_ends if d >= pd.Timestamp("2016-09-30")]

    screen_dates = _screen_dates(idx)
    rows = []
    for d in month_ends:
        # most recent reconstitution on or before d
        year = max(y for y, sd in screen_dates.items() if sd <= d)
        members = memberships[year]
        px = close_ff.loc[d].reindex(members)
        mcap = px * shares_ff.loc[d].reindex(members)
        adv = dollar_vol_20d.loc[d].reindex(members)
        rows.append(
            pd.DataFrame(
                {
                    "date": d,
                    "ticker": members,
                    "market_cap": mcap.values,
                    "avg_dollar_volume": adv.values,
                    "in_universe": ((adv > MIN_DOLLAR_VOLUME) & px.notna()).values,
                }
            )
        )
    universe = pd.concat(rows, ignore_index=True)
    universe.to_parquet(UNIVERSE_FILE, compression="snappy", index=False)
    return universe


if __name__ == "__main__":
    from data_equity import build_fundamentals, load_price_matrices, save_universe_subset

    print("loading SimFin daily price matrices...", flush=True)
    mats = load_price_matrices()
    print(f"prices: {mats['adj_close'].shape[0]} days x {mats['adj_close'].shape[1]} tickers", flush=True)
    universe = build_universe(mats)
    n = universe.loc[universe["in_universe"], "ticker"].nunique()
    print(f"universe built: {len(universe):,} rows, {n:,} unique in-universe tickers", flush=True)
    cols = save_universe_subset(mats, universe)
    print(f"saved prices_r2000.parquet / volume_r2000.parquet ({len(cols)} tickers)", flush=True)
    build_fundamentals(universe)
    print("saved fundamentals_r2000.parquet", flush=True)
