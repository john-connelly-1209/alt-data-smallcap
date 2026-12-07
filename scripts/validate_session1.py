"""Session 1 validation: universe construction and equity data layer."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

pd.set_option("display.width", 140)


def hr(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


universe = pd.read_parquet(DATA / "universe.parquet")
screens = pd.read_parquet(DATA / "june_screens.parquet")
prices = pd.read_parquet(DATA / "prices_r2000.parquet")
volume = pd.read_parquet(DATA / "volume_r2000.parquet")
fundamentals = pd.read_parquet(DATA / "fundamentals_r2000.parquet")

universe["date"] = pd.to_datetime(universe["date"])
screen_dates = sorted(screens.groupby("year")["screen_date"].first())

hr("Universe size per screen year (Sep 2016, then June 2017-2024)")
at_screen = universe[universe["date"].isin(screen_dates)]
by_year = at_screen.groupby(at_screen["date"].dt.year).agg(
    members=("ticker", "size"),
    after_liquidity=("in_universe", "sum"),
)
by_year["removed_by_filter"] = by_year["members"] - by_year["after_liquidity"]
print(by_year.to_string())
print("\nExpected: 2,000 members before filter (ranks 1001-3000), 1,400-1,800 after.")

hr("Market cap range (in-universe, all months)")
mc = universe.loc[universe["in_universe"], "market_cap"].dropna()
print(f"min:    ${mc.min():>15,.0f}")
print(f"median: ${mc.median():>15,.0f}")
print(f"max:    ${mc.max():>15,.0f}")
print("Expected median ~$800M-$1.5B (note: early years skew lower because the")
print("SimFin ranked pool is thinner, so ranks 1001-3000 reach deeper).")

hr("Liquidity filter impact per year (all month-ends)")
imp = universe.groupby(universe["date"].dt.year).agg(
    member_months=("ticker", "size"),
    in_universe_months=("in_universe", "sum"),
)
imp["pct_removed"] = (100 * (1 - imp["in_universe_months"] / imp["member_months"])).round(1)
print(imp.to_string())

hr("Price / volume data coverage (in-universe stock-months)")
in_u = universe[universe["in_universe"]].copy()
idx = pd.MultiIndex.from_frame(in_u[["date", "ticker"]])
px_cov = prices.stack().reindex(idx).notna().mean()
vol_cov = volume.stack().reindex(idx).notna().mean()
print(f"price coverage:  {100 * px_cov:.1f}%  (expect >95%)")
print(f"volume coverage: {100 * vol_cov:.1f}%  (expect >95%)")

hr("Fundamental coverage (SimFin)")
u_tickers = set(in_u["ticker"].unique())
f_tickers = set(fundamentals["Ticker"].unique())
cov = len(u_tickers & f_tickers) / len(u_tickers)
print(f"universe tickers with SimFin fundamentals: {100 * cov:.1f}%  (expect 60-70%)")

hr("Total unique tickers")
print(f"unique tickers ever in universe (post-filter): {len(u_tickers):,}")
print(f"unique tickers ever members (pre-filter):      {universe['ticker'].nunique():,}")

hr("Sample months")
for d in ["2017-06", "2020-06", "2024-06"]:
    m = in_u[in_u["date"].dt.to_period("M") == pd.Period(d, "M")]
    print(
        f"{d}: {len(m):>5} stocks | median mktcap ${m['market_cap'].median() / 1e6:,.0f}M | "
        f"median $vol ${m['avg_dollar_volume'].median() / 1e6:.2f}M"
    )

hr("Sanity check: no top-1000 (S&P 500 scale) names in universe")
member_years = at_screen[["date", "ticker"]].assign(year=at_screen["date"].dt.year)
ranks = screens.merge(member_years, on=["year", "ticker"], how="inner")
bad_rank = ranks[ranks["cap_rank"] < 1001]
print(f"members with cap rank < 1001 at their screen: {len(bad_rank)}  (must be 0)")

sp500 = set(
    pd.read_parquet(DATA / "sp500_current.parquet")["Symbol"].str.replace(".", "-", regex=False)
)
overlap = u_tickers & sp500
print(f"overlap with CURRENT S&P 500 members: {len(overlap)}")
if overlap:
    print(f"  {sorted(overlap)[:25]}")
    print(
        "  Note: overlap with the *current* S&P 500 list is expected for stocks that\n"
        "  were small-cap in 2016-2024 and promoted later (e.g. SMCI path); the\n"
        "  point-in-time rank check above is the real test."
    )

print("\nSession 1 validation complete.")
