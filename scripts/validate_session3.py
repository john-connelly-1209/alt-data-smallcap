"""Session 3 validation: feature matrix coverage, correlations, sanity checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

import features_alt as fa  # noqa: E402
import features_trad as ft  # noqa: E402


def hr(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


mat = pd.read_parquet(DATA / "feature_matrix_r2000.parquet")
cov = pd.read_csv(DATA / "feature_coverage_r2000.csv")
alt_cov = cov[cov["block"] == "alt"]
trad_cov = cov[cov["block"] == "traditional"]
feats = list(cov["feature"])

# ------------------------------------------------------------------ shape --
hr("Feature matrix")
print(f"shape:            {mat.shape[0]:,} stock-months x {len(feats)} features")
print(f"months:           {mat['date'].nunique()}  "
      f"({mat['date'].min().date()} .. {mat['date'].max().date()})")
print(f"unique tickers:   {mat['ticker'].nunique():,}")
print(f"stocks per month: median {mat.groupby('date').size().median():.0f}, "
      f"min {mat.groupby('date').size().min()}, max {mat.groupby('date').size().max()}")
print(f"features:         {len(trad_cov)} traditional + {len(alt_cov)} alternative")
print("\nbrief expected ~1,500 stocks x ~96 months x ~89 features; the feature")
print("count is lower because 5 project-1 factor-score features have no")
print("small-cap equivalent and 9 more were dropped as >50% missing.")

# ------------------------------------------------------- alt-data coverage --
hr("Alternative-data feature coverage (raw, pre median-fill)")
print(f"{'feature':22} {'source':11} {'coverage':>9} {'in-era':>8}   brief expectation")
exp = {"wikipedia": "~70%", "gtrends": "~50%", "patents": "~60%"}
for _, r in alt_cov.iterrows():
    print(f"{r['feature']:22} {r['category']:11} {r['coverage']:9.1%} "
          f"{r['coverage_fund_era']:8.1%}   {exp.get(r['category'], '')}")

print("\nCoverage is per stock-month across the whole panel. Wikipedia lands")
print("below its ~70% target because only 49% of universe tickers matched an")
print("article at all (small-cap obscurity, documented in Session 2).")

# --------------------------------------------------- traditional coverage --
hr("Traditional feature coverage by category")
tc = trad_cov.groupby("category").agg(
    n=("feature", "size"), mean_cov=("coverage", "mean"),
    mean_cov_era=("coverage_fund_era", "mean")).sort_values("n", ascending=False)
for cat, r in tc.iterrows():
    print(f"  {cat:14} {int(r['n']):3d} features   coverage {r['mean_cov']:5.1%} "
          f"overall, {r['mean_cov_era']:5.1%} in-era")
print("\nPrice/technical features are ~100% covered; fundamentals-derived")
print("features sit near 55% because 81% of universe tickers have SimFin data")
print("and TTM aggregates need 4 consecutive quarters on top of that.")

# ------------------------------------------------------------ correlations --
hr("Alt vs traditional feature correlation (|r| > 0.7 flagged as redundant)")
alt_names = list(alt_cov["feature"])
trad_names = list(trad_cov["feature"])
corr = mat[alt_names + trad_names].corr()
block = corr.loc[alt_names, trad_names]
flagged = [(a, t, block.loc[a, t]) for a in alt_names for t in trad_names
           if abs(block.loc[a, t]) > 0.7]
if flagged:
    for a, t, c in sorted(flagged, key=lambda x: -abs(x[2])):
        print(f"  REDUNDANT  {a:20} ~ {t:20} r={c:+.3f}")
else:
    print("  none — no alt feature is a proxy for a traditional one")
top = block.abs().max(axis=1)
print("\nstrongest traditional correlate per alt feature:")
for a in alt_names:
    t = block.loc[a].abs().idxmax()
    print(f"  {a:22} {t:22} r={block.loc[a, t]:+.3f}")

# --------------------------------------------------- within-alt redundancy --
hr("Within-alt correlation")
ac = mat[alt_names].corr()
pairs = [(a, b, ac.loc[a, b]) for i, a in enumerate(alt_names) for b in alt_names[i + 1:]
         if abs(ac.loc[a, b]) > 0.7]
if pairs:
    for a, b, c in sorted(pairs, key=lambda x: -abs(x[2])):
        print(f"  {a:22} ~ {b:22} r={c:+.3f}")
else:
    print("  no pair above |r| = 0.7")

# ----------------------------------------------------------- sanity checks --
hr("Sanity checks")
ok = True

# 1. preprocessing: continuous features are uniform ranks in [0,1]
cont = [f for f in feats if f not in fa.BINARY_FEATURES]
bad_range = [f for f in cont if mat[f].min() < 0 or mat[f].max() > 1]
print(f"continuous features within [0,1]:      {'PASS' if not bad_range else 'FAIL ' + str(bad_range)}")
ok &= not bad_range

# 2. binary features take only {0, 0.5, 1}
bad_bin = [f for f in fa.BINARY_FEATURES if f in mat.columns
           and not set(mat[f].dropna().unique()) <= {0.0, 0.5, 1.0}]
print(f"binary features in {{0, 0.5, 1}}:        {'PASS' if not bad_bin else 'FAIL ' + str(bad_bin)}")
ok &= not bad_bin

# 3. no NaNs left in the model matrix
n_nan = int(mat[feats].isna().sum().sum())
print(f"no NaNs after median-fill:             {'PASS' if n_nan == 0 else f'FAIL ({n_nan:,})'}")
ok &= n_nan == 0

# 4. target present and sane
fr = mat["forward_return"]
print(f"forward return coverage:               {fr.notna().mean():.1%}")
print(f"  mean {fr.mean():+.4f}  median {fr.median():+.4f}  "
      f"p1 {fr.quantile(.01):+.2f}  p99 {fr.quantile(.99):+.2f}")
n_total_loss = int((fr <= -0.999).sum())
print(f"  delisting months booked at -100%:    {n_total_loss}")

# 5. leakage smell test: no feature should predict the target strongly
tgt = mat["forward_return_rank"]
ic_all = mat[feats].corrwith(tgt, method="spearman").abs().sort_values(ascending=False)
print(f"max |rank corr| of any feature with target: {ic_all.iloc[0]:.3f} ({ic_all.index[0]})")
print(f"  {'PASS — no leakage smell' if ic_all.iloc[0] < 0.15 else 'CHECK — suspiciously high'}")
ok &= ic_all.iloc[0] < 0.15
print("  top 5:", ", ".join(f"{k} {v:.3f}" for k, v in ic_all.head(5).items()))

# 6. universe/target alignment: last month has no forward return
last = mat[mat["date"] == mat["date"].max()]
print(f"final month has no forward return:     "
      f"{'PASS' if last['forward_return'].notna().sum() == 0 else 'FAIL'}")

# ------------------------------------------------------------------ EDGAR --
hr("EDGAR stretch-goal hook")
if fa.edgar_available():
    print("EDGAR score parquets found — EDGAR features ARE included.")
else:
    print("EDGAR scores not found — skipping EDGAR features.")
    print("Run the LLM scoring stretch goal to add them.")
    print(f"  expects: {fa.EDGAR_SENTIMENT_PATH.name} and {fa.EDGAR_ACCOUNTING_PATH.name}")
    print("  features_alt.edgar_features() picks them up automatically; no code change needed.")

print("\n" + "=" * 70)
print(f"Session 3 validation {'complete — all checks passed.' if ok else 'COMPLETE WITH FAILURES (see above).'}")
