"""Assemble the full feature matrix: traditional + alternative + target.

Builds the monthly stock-month skeleton from the Session 1 universe, attaches
the traditional features (features_trad) and the alt-data features
(features_alt), applies project 3's cross-sectional preprocessing, and writes
``data/feature_matrix_r2000.parquet``.

Preprocessing per month, unchanged from project 3: winsorize each raw feature
at the 1st/99th percentile, convert to a uniform [0,1] cross-sectional
percentile rank, then fill what is still missing with the cross-sectional
median (rank 0.5). Never forward-fill across time.

Two rules differ from a literal port, both because alt data is structurally
sparse in a way project 3's features were not:

  * **The >50%-missing drop rule applies to traditional features only.**
    Project 3 dropped any feature missing in more than half the panel. Here
    that rule would delete the entire Wikipedia and patent blocks (47% and 43%
    universe coverage), which are the object of the study -- the low coverage
    IS the finding, not a defect. Alt features are therefore exempt and are
    kept whatever their coverage.
  * **Binary flags are not ranked.** See features_alt; they stay 0/1 with 0.5
    meaning "no data".

Target: forward 1-month return and its cross-sectional rank. A stock whose
price series ends mid-sample is treated as a -100% return in its final month
(the conservative delisting convention chosen in Session 1), not as missing --
otherwise the survivors' returns are the only ones the model ever sees.

Run ``python src/features.py`` to build the matrix.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
import features_trad as ft  # noqa: E402
import features_alt as fa  # noqa: E402

OUT_PATH = DATA_DIR / "feature_matrix_r2000.parquet"
COVERAGE_PATH = DATA_DIR / "feature_coverage_r2000.csv"

# First month with usable TTM fundamentals: SimFin quarterlies begin
# 2016-07-31, a TTM sum needs 4 quarters, and availability is Report Date +60d.
FUND_ERA_START = "2018-01-01"


def build_skeleton() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """One row per in-universe stock-month that also has a price."""
    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    uni = uni[uni["in_universe"]].copy()
    uni["date"] = pd.to_datetime(uni["date"])
    dates = pd.DatetimeIndex(sorted(uni["date"].unique()))

    px = ft.load_prices()
    have_price = ft._sample(px, dates).notna()
    hp = have_price.stack()
    hp.index.names = ["date", "ticker"]
    hp = hp.rename("has_price").reset_index()

    skel = uni[["date", "ticker", "market_cap", "avg_dollar_volume"]].merge(
        hp, on=["date", "ticker"], how="left"
    )
    skel = skel[skel["has_price"].fillna(False)].drop(columns="has_price")
    return skel.reset_index(drop=True), dates


def add_forward_returns(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward 1-month return, with delisting booked as -100%."""
    px = ft.load_prices()
    mc = ft._sample(px, dates)
    fwd = mc.shift(-1) / mc - 1

    # A ticker with a price this month and none in any later month has
    # delisted; book -100% rather than NaN. The final month of the panel is
    # exempt -- there "no later price" just means the sample ended.
    valid = mc.notna()
    after_any = valid.iloc[::-1].cummax().iloc[::-1].shift(-1).fillna(False).astype(bool)
    delisted = valid & ~after_any
    delisted.iloc[-1] = False
    n_delist = int(delisted.sum().sum())
    fwd = fwd.where(~delisted, -1.0)
    print(f"forward returns: {n_delist} delisting months booked at -100%", flush=True)

    fwd_long = ft._stack(fwd, "forward_return")
    df = df.merge(fwd_long, on=["date", "ticker"], how="left")
    df["forward_return_rank"] = df.groupby("date")["forward_return"].transform(
        lambda s: s.rank(pct=True)
    )
    return df


def _winsor_rank(s: pd.Series) -> pd.Series:
    if s.notna().sum() == 0:
        return s
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi).rank(pct=True)


def preprocess(raw: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = raw[["date", "ticker"]].copy()
    grp = raw.groupby("date", group_keys=False)
    for f in features:
        if f in fa.BINARY_FEATURES:
            out[f] = raw[f].fillna(0.5)  # 0 / 1 / 0.5="no data"
        else:
            out[f] = grp[f].apply(_winsor_rank).fillna(0.5)
    for col in ["forward_return", "forward_return_rank", "sector"]:
        out[col] = raw[col].values
    return out


def build_feature_matrix(save: bool = True) -> pd.DataFrame:
    skel, dates = build_skeleton()
    print(f"skeleton: {len(skel):,} stock-months, {len(dates)} months, "
          f"{skel['ticker'].nunique():,} unique tickers", flush=True)

    raw = ft.build_trad_matrix(skel, dates)

    alt_wide, alt_names = fa.build_alt_features(dates)
    for name, wide in alt_wide.items():
        raw = raw.merge(ft._stack(wide, name), on=["date", "ticker"], how="left")

    raw = add_forward_returns(raw, dates)

    # >50%-missing rule: traditional features only (see module docstring),
    # measured both overall and within the fundamentals era, keeping a feature
    # if either passes. Without the second window every TTM-based feature is
    # dropped on a technicality: SimFin's quarterlies start 2016-07-31 and a
    # TTM aggregate needs 4 of them, so nothing has one until late 2017 --
    # ~15 months of structurally-empty panel that drags the overall rate just
    # past 50% for features that are ~55% covered once the data exists.
    era = raw[raw["date"] >= FUND_ERA_START]
    keep_trad, dropped = [], []
    for f in ft.ALL_TRAD_FEATURES:
        miss = raw[f].isna().mean()
        miss_era = era[f].isna().mean() if len(era) else miss
        if min(miss, miss_era) > 0.50:
            dropped.append((f, miss, miss_era))
        else:
            keep_trad.append(f)
    if dropped:
        print("dropped (>50% missing overall AND in-era, traditional only):", flush=True)
        for f, m, me in dropped:
            print(f"    {f:24} {m:.0%} overall, {me:.0%} in-era", flush=True)

    keep = keep_trad + alt_names
    cov = pd.DataFrame({
        "feature": keep,
        "block": ["traditional"] * len(keep_trad) + ["alt"] * len(alt_names),
        "category": [ft.category_of(f) for f in keep_trad]
        + [next(k for k, v in fa.ALT_FEATURES.items() if f in v) if any(
            f in v for v in fa.ALT_FEATURES.values()) else "edgar" for f in alt_names],
        "coverage": [raw[f].notna().mean() for f in keep],
        "coverage_fund_era": [era[f].notna().mean() for f in keep],
    })

    matrix = preprocess(raw, keep)
    cols = ["date", "ticker"] + keep + ["forward_return", "forward_return_rank", "sector"]
    matrix = matrix[cols].sort_values(["date", "ticker"]).reset_index(drop=True)

    if save:
        matrix.to_parquet(OUT_PATH, compression="snappy", index=False)
        cov.to_csv(COVERAGE_PATH, index=False)
        print(f"saved {OUT_PATH.name}  shape={matrix.shape}", flush=True)
        print(f"saved {COVERAGE_PATH.name}", flush=True)

    matrix.attrs["features"] = keep
    matrix.attrs["trad_features"] = keep_trad
    matrix.attrs["alt_features"] = alt_names
    return matrix


if __name__ == "__main__":
    build_feature_matrix()
