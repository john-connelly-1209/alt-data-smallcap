"""Traditional factor features, ported from ml-alpha-discovery (project 3).

The feature definitions are project 3's, recomputed on the Russell 2000 screen
built in Session 1. Four adaptations were forced by the different data layer;
each is a deviation from a literal port and is flagged at its call site:

1. **No SPY column.** Project 3's price file carried SPY, used as the market
   leg of `beta` and `idio_vol`. This project's price matrix holds universe
   members only, so the market proxy is the equal-weight daily return of the
   universe itself. For a small-cap project that is arguably the better
   benchmark anyway -- Session 4 builds the same equal-weight R2000 series as
   its portfolio benchmark -- but the betas are betas against small-caps, not
   against the S&P 500, and are not comparable to project 3's.

2. **No project-1 factor scores.** `fs_value`, `fs_momentum`, `fs_quality`,
   `fs_low_vol` and `composite_z` came from the factor-portfolio repo's
   quarterly z-scores, which only ever covered the S&P 500. There is no
   small-cap equivalent, so those 5 features are dropped: 81 -> 76.

3. **Market cap and turnover come from the universe panel.** Session 1 already
   repaired SimFin's share-count errors and stored `market_cap` and
   `avg_dollar_volume` per stock-month, so value ratios key off that rather
   than re-deriving shares from the income statement. `turnover_ratio` becomes
   dollar volume / market cap, which is unit-consistent and sidesteps the
   split-adjustment mismatch between the raw share count and the adjusted
   volume series.

4. **Sector is SimFin's industry code, not GICS.** `IndustryId // 1000` gives
   12 sectors, used only as a grouping key for the sector-relative features.

Everything else -- window lengths, the 60-day fundamental availability lag,
the sign-safe growth formulas -- is unchanged from project 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR, SIMFIN_DIR  # noqa: E402

TRADING_DAYS = 252
FUND_LAG_DAYS = 60  # availability = Report Date + 60 days (leak-safe; see project 3)

FEATURE_CATEGORIES: dict[str, list[str]] = {
    "value": [
        "pe", "pb", "ps", "pfcf", "ev_ebitda",
        "earnings_yield", "dividend_yield", "book_to_market",
        "ev_sales", "ev_ebit", "fcf_yield", "ev_fcf",
    ],
    "momentum": [
        "mom_12_1", "mom_6_1", "mom_3_1", "reversal_1m",
        "high_52w_ratio", "price_acceleration",
        "mom_9_1", "dist_low_52w", "mom_6_1_vol_adj",
    ],
    "quality": [
        "roe", "roa", "gross_margin", "asset_turnover", "debt_to_equity",
        "current_ratio", "accruals", "earnings_variability", "gross_profitability",
        "net_margin", "operating_margin", "roic", "cash_ratio",
        "asset_growth", "equity_growth", "op_margin_change",
    ],
    "low_vol_risk": [
        "vol_60d", "vol_252d", "idio_vol", "downside_dev", "max_dd_60d", "beta",
        "vol_21d", "skew_252", "kurt_252", "max_ret_60d", "vol_ratio_60_252",
    ],
    "technical": [
        "rsi_14", "macd_hist", "bollinger_pctb", "atr_proxy", "volume_ratio_20_60",
        "obv_slope", "price_vs_50ma", "price_vs_200ma", "ma_cross_50_200",
        "turnover_ratio",
        "rsi_28", "boll_bandwidth", "price_vs_20ma", "amihud_illiq", "stoch_pct_k_252",
    ],
    "earnings": [
        "earnings_surprise", "sue", "earnings_momentum", "revenue_growth",
        "eps_ttm_growth", "gp_growth", "ni_growth",
    ],
    "alt_composite": [
        "sector_rel_mom", "sector_rel_value", "mktcap_quintile",
        "log_size", "sector_rel_quality", "sector_rel_mom_6",
    ],
}
ALL_TRAD_FEATURES = [f for feats in FEATURE_CATEGORIES.values() for f in feats]


def category_of(feature: str) -> str:
    for cat, feats in FEATURE_CATEGORIES.items():
        if feature in feats:
            return cat
    return "unknown"


# ===========================================================================
# Loaders
# ===========================================================================
def load_prices() -> pd.DataFrame:
    px = pd.read_parquet(DATA_DIR / "prices_r2000.parquet")
    px.index = pd.to_datetime(px.index)
    return px.sort_index()


def load_volume() -> pd.DataFrame:
    vol = pd.read_parquet(DATA_DIR / "volume_r2000.parquet")
    vol.index = pd.to_datetime(vol.index)
    return vol.sort_index()


def sector_map() -> dict[str, int]:
    """SimFin ticker -> sector code (IndustryId // 1000). 12 sectors."""
    comp = pd.read_csv(SIMFIN_DIR / "us-companies.csv", sep=";", index_col="Ticker")
    comp = comp[~comp.index.duplicated()]
    ind = comp["IndustryId"].dropna()
    return {t: int(v // 1000) for t, v in ind.items()}


def _sample(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Latest trading-day value on or before each calendar month-end."""
    return daily.sort_index().reindex(dates, method="ffill")


# ===========================================================================
# Price / volume features
# ===========================================================================
def compute_price_features(
    px: pd.DataFrame, vol: pd.DataFrame, dates: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    close = px
    ret = close.pct_change()
    # Adaptation 1: equal-weight universe return stands in for SPY.
    mkt_ret = ret.mean(axis=1)

    feats: dict[str, pd.DataFrame] = {}

    # --- Momentum (from month-end closes) ---
    mc = _sample(close, dates)
    feats["mom_12_1"] = mc.shift(1) / mc.shift(12) - 1
    feats["mom_6_1"] = mc.shift(1) / mc.shift(6) - 1
    feats["mom_3_1"] = mc.shift(1) / mc.shift(3) - 1
    feats["reversal_1m"] = mc / mc.shift(1) - 1
    high_252 = close.rolling(TRADING_DAYS, min_periods=100).max()
    low_252 = close.rolling(TRADING_DAYS, min_periods=100).min()
    feats["high_52w_ratio"] = _sample(close / high_252, dates)
    feats["dist_low_52w"] = _sample(close / low_252 - 1, dates)
    feats["stoch_pct_k_252"] = _sample((close - low_252) / (high_252 - low_252), dates)
    feats["price_acceleration"] = (mc.shift(1) / mc.shift(6) - 1) - (
        mc.shift(7) / mc.shift(12) - 1
    )
    feats["mom_9_1"] = mc.shift(1) / mc.shift(9) - 1

    # --- Low-vol / risk ---
    vol_60d_d = ret.rolling(60, min_periods=30).std() * np.sqrt(TRADING_DAYS)
    vol_252d_d = ret.rolling(TRADING_DAYS, min_periods=120).std() * np.sqrt(TRADING_DAYS)
    feats["vol_60d"] = _sample(vol_60d_d, dates)
    feats["vol_252d"] = _sample(vol_252d_d, dates)
    feats["vol_21d"] = _sample(ret.rolling(21, min_periods=15).std() * np.sqrt(TRADING_DAYS), dates)
    feats["vol_ratio_60_252"] = _sample(vol_60d_d / vol_252d_d, dates)
    feats["skew_252"] = _sample(ret.rolling(TRADING_DAYS, min_periods=120).skew(), dates)
    feats["kurt_252"] = _sample(ret.rolling(TRADING_DAYS, min_periods=120).kurt(), dates)
    feats["max_ret_60d"] = _sample(ret.rolling(60, min_periods=30).max(), dates)
    feats["mom_6_1_vol_adj"] = feats["mom_6_1"] / feats["vol_252d"]

    win = TRADING_DAYS
    var_m = mkt_ret.rolling(win, min_periods=120).var()
    cov = ret.rolling(win, min_periods=120).cov(mkt_ret)
    beta = cov.div(var_m, axis=0)
    feats["beta"] = _sample(beta, dates)
    var_i = ret.rolling(win, min_periods=120).var()
    resid_var = (var_i - beta.pow(2).mul(var_m, axis=0)).clip(lower=0)
    feats["idio_vol"] = _sample(np.sqrt(resid_var) * np.sqrt(TRADING_DAYS), dates)
    downside = ret.where(ret < 0)
    feats["downside_dev"] = _sample(
        downside.rolling(TRADING_DAYS, min_periods=60).std() * np.sqrt(TRADING_DAYS), dates
    )
    roll_max = close.rolling(60, min_periods=20).max()
    dd = close / roll_max - 1
    feats["max_dd_60d"] = _sample(dd.rolling(60, min_periods=20).min(), dates)

    # --- Technical ---
    feats["rsi_14"] = _sample(_rsi(close, 14), dates)
    feats["rsi_28"] = _sample(_rsi(close, 28), dates)
    feats["macd_hist"] = _sample(_macd_hist(close), dates)
    feats["bollinger_pctb"] = _sample(_bollinger_pctb(close, 20, 2), dates)
    bb_ma = close.rolling(20, min_periods=20).mean()
    bb_sd = close.rolling(20, min_periods=20).std()
    feats["boll_bandwidth"] = _sample(4 * bb_sd / bb_ma, dates)
    atr = close.diff().abs().rolling(14, min_periods=7).mean() / close
    feats["atr_proxy"] = _sample(atr, dates)
    feats["volume_ratio_20_60"] = _sample(
        vol.rolling(20, min_periods=10).mean() / vol.rolling(60, min_periods=30).mean(),
        dates,
    )
    feats["obv_slope"] = _sample(_obv_slope(close, vol, 20), dates)
    dollar_vol = (close * vol).replace(0, np.nan)
    feats["amihud_illiq"] = _sample(
        (ret.abs() / dollar_vol).rolling(21, min_periods=10).mean() * 1e9, dates
    )
    sma20 = close.rolling(20, min_periods=10).mean()
    sma50 = close.rolling(50, min_periods=25).mean()
    sma200 = close.rolling(200, min_periods=100).mean()
    feats["price_vs_20ma"] = _sample(close / sma20 - 1, dates)
    feats["price_vs_50ma"] = _sample(close / sma50 - 1, dates)
    feats["price_vs_200ma"] = _sample(close / sma200 - 1, dates)
    feats["ma_cross_50_200"] = _sample(sma50 / sma200 - 1, dates)
    return feats


def _rsi(close: pd.DataFrame, n: int) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(n, min_periods=n).mean()
    avg_loss = loss.rolling(n, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _macd_hist(close: pd.DataFrame) -> pd.DataFrame:
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    return (macd - signal) / close


def _bollinger_pctb(close: pd.DataFrame, n: int, k: float) -> pd.DataFrame:
    ma = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    upper, lower = ma + k * sd, ma - k * sd
    return (close - lower) / (upper - lower)


def _obv_slope(close: pd.DataFrame, vol: pd.DataFrame, n: int) -> pd.DataFrame:
    direction = np.sign(close.diff())
    obv = (direction * vol).cumsum()
    avg_vol = vol.rolling(n, min_periods=n // 2).mean()
    return (obv - obv.shift(n)) / (n * avg_vol)


# ===========================================================================
# Fundamentals (SimFin quarterlies, point-in-time via Report Date + 60d)
# ===========================================================================
def _load_fundamentals() -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "fundamentals_r2000.parquet")
    df["Report Date"] = pd.to_datetime(df["Report Date"])
    df = df[df["Report Date"].notna()]
    df = df.sort_values(["Ticker", "Report Date"]).drop_duplicates(
        ["Ticker", "Fiscal Year", "Fiscal Period"], keep="first"
    )
    df["Dividends Paid"] = df["Dividends Paid"].fillna(0)
    df["avail_date"] = df["Report Date"] + pd.Timedelta(days=FUND_LAG_DAYS)
    return df.reset_index(drop=True)


def _ttm(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("Ticker")[col].transform(lambda s: s.rolling(4, min_periods=4).sum())


def build_fundamentals() -> pd.DataFrame:
    df = _load_fundamentals()
    shares = df["Shares (Diluted)"].where(df["Shares (Diluted)"].abs() > 0, df["Shares (Basic)"])
    df["shares_out"] = shares.abs()

    ni_ttm = _ttm(df, "Net Income")
    nic_ttm = _ttm(df, "Net Income (Common)")
    rev_ttm = _ttm(df, "Revenue")
    gp_ttm = _ttm(df, "Gross Profit")
    oi_ttm = _ttm(df, "Operating Income (Loss)")
    df["_da"] = df["Depreciation & Amortization_cf"].fillna(df["Depreciation & Amortization"])
    da_ttm = _ttm(df, "_da").abs()
    cfo_ttm = _ttm(df, "Net Cash from Operating Activities")
    capex_ttm = _ttm(df, "Change in Fixed Assets & Intangibles")
    div_ttm = _ttm(df, "Dividends Paid")

    ta = df["Total Assets"]
    te = df["Total Equity"].replace(0, np.nan)
    tca = df["Total Current Assets"]
    tcl = df["Total Current Liabilities"].replace(0, np.nan)
    total_debt = df["Short Term Debt"].fillna(0) + df["Long Term Debt"].fillna(0)
    cash = df["Cash, Cash Equivalents & Short Term Investments"].fillna(0)

    out = pd.DataFrame({"ticker": df["Ticker"], "avail_date": df["avail_date"]})
    out["shares_out"] = df["shares_out"]
    out["ni_ttm"] = ni_ttm
    out["nic_ttm"] = nic_ttm
    out["rev_ttm"] = rev_ttm
    out["gp_ttm"] = gp_ttm
    out["oi_ttm"] = oi_ttm
    out["ebitda_ttm"] = oi_ttm + da_ttm
    out["fcf_ttm"] = cfo_ttm + capex_ttm
    out["div_ttm"] = div_ttm
    out["cfo_ttm"] = cfo_ttm
    out["total_equity"] = te
    out["total_assets"] = ta
    out["total_debt"] = total_debt
    out["cash"] = cash

    out["roe"] = ni_ttm / te
    out["roa"] = ni_ttm / ta
    out["gross_margin"] = gp_ttm / rev_ttm
    out["asset_turnover"] = rev_ttm / ta
    out["debt_to_equity"] = total_debt / te
    out["current_ratio"] = tca / tcl
    out["accruals"] = (ni_ttm - cfo_ttm) / ta
    out["gross_profitability"] = gp_ttm / ta
    out["net_margin"] = ni_ttm / rev_ttm
    out["operating_margin"] = oi_ttm / rev_ttm
    out["roic"] = oi_ttm / (total_debt + te)
    out["cash_ratio"] = cash / tcl

    tkr = df["Ticker"]
    out["asset_growth"] = ta / ta.groupby(tkr).shift(4) - 1
    out["equity_growth"] = te / te.groupby(tkr).shift(4) - 1
    op_margin = oi_ttm / rev_ttm
    out["op_margin_change"] = op_margin - op_margin.groupby(tkr).shift(4)
    eps_ttm = nic_ttm / df["shares_out"].replace(0, np.nan)
    out["eps_ttm_growth"] = eps_ttm / eps_ttm.groupby(tkr).shift(4).abs() - np.sign(
        eps_ttm.groupby(tkr).shift(4)
    )
    out["gp_growth"] = gp_ttm / gp_ttm.groupby(tkr).shift(4).abs() - np.sign(
        gp_ttm.groupby(tkr).shift(4)
    )
    out["ni_growth"] = ni_ttm / ni_ttm.groupby(tkr).shift(4).abs() - np.sign(
        ni_ttm.groupby(tkr).shift(4)
    )

    q_roe = df["Net Income"] / te
    out["earnings_variability"] = q_roe.groupby(tkr).transform(
        lambda s: s.rolling(20, min_periods=8).std()
    )

    eps = df["Net Income (Common)"] / df["shares_out"].replace(0, np.nan)
    g = df.groupby("Ticker")
    eps_lag4 = g["Net Income (Common)"].shift(4) / g["shares_out"].shift(4).replace(0, np.nan)
    diff = eps - eps_lag4
    sue_std = diff.groupby(tkr).transform(lambda s: s.rolling(8, min_periods=4).std())
    out["sue"] = diff / sue_std.replace(0, np.nan)
    out["earnings_momentum"] = eps / eps_lag4.abs() - np.sign(eps_lag4)
    rev_lag4 = g["Revenue"].shift(4)
    out["revenue_growth"] = df["Revenue"] / rev_lag4.abs() - np.sign(rev_lag4)
    # SimFin carries no analyst estimates, so this stays all-NaN and is dropped
    # by the >50%-missing rule downstream (same as project 3).
    out["earnings_surprise"] = np.nan

    return out.sort_values(["ticker", "avail_date"]).reset_index(drop=True)


# ===========================================================================
# Assembly onto the monthly skeleton
# ===========================================================================
def _stack(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    s = wide.stack()
    s.index.names = ["date", "ticker"]
    return s.rename(name).reset_index()


def build_trad_matrix(skel: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Attach every traditional raw feature to the (date, ticker) skeleton."""
    px = load_prices()
    vol = load_volume()

    pfeats = compute_price_features(px, vol, dates)
    out = skel.copy()
    for name, wide in pfeats.items():
        out = out.merge(_stack(wide, name), on=["date", "ticker"], how="left")

    fund = build_fundamentals().sort_values("avail_date").reset_index(drop=True)
    fund["avail_date"] = fund["avail_date"].astype("datetime64[ns]")
    out["date"] = out["date"].astype("datetime64[ns]")
    out = out.sort_values("date").reset_index(drop=True)
    out = pd.merge_asof(
        out, fund, left_on="date", right_on="avail_date", by="ticker", direction="backward"
    )

    # Adaptation 3: market cap / dollar volume come from the Session 1 panel,
    # which uses the repaired share counts.
    mcap = out["market_cap"]
    ev = mcap + out["total_debt"] - out["cash"]
    out["pe"] = mcap / out["ni_ttm"]
    out["pb"] = mcap / out["total_equity"]
    out["ps"] = mcap / out["rev_ttm"]
    out["pfcf"] = mcap / out["fcf_ttm"]
    out["ev_ebitda"] = ev / out["ebitda_ttm"]
    out["ev_sales"] = ev / out["rev_ttm"]
    out["ev_ebit"] = ev / out["oi_ttm"]
    out["ev_fcf"] = ev / out["fcf_ttm"]
    out["earnings_yield"] = out["ni_ttm"] / mcap
    out["fcf_yield"] = out["fcf_ttm"] / mcap
    out["dividend_yield"] = -out["div_ttm"] / mcap
    out["book_to_market"] = out["total_equity"] / mcap
    out["turnover_ratio"] = out["avg_dollar_volume"] / mcap.replace(0, np.nan)
    out["log_size"] = np.log(mcap.where(mcap > 0))

    # Adaptation 4: SimFin sector code as the grouping key.
    smap = sector_map()
    out["sector"] = out["ticker"].map(smap).fillna(-1).astype(int)
    for name, base in [
        ("sector_rel_mom", "mom_12_1"),
        ("sector_rel_value", "book_to_market"),
        ("sector_rel_mom_6", "mom_6_1"),
        ("sector_rel_quality", "roe"),
    ]:
        out[name] = out[base] - out.groupby(["date", "sector"])[base].transform("mean")
    out["mktcap_quintile"] = out.groupby("date")["market_cap"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop")
        if s.notna().sum() >= 5 else np.nan
    )
    return out
