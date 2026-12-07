"""Session 2 validation: alternative data collection.

Safe to run while pulls are still in progress — reports partial coverage
and says so.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

pd.set_option("display.width", 140)


def hr(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


uni = pd.read_parquet(DATA / "universe.parquet")
n_universe = uni.loc[uni["in_universe"], "ticker"].nunique()
coverage = {}

# ------------------------------------------------------------------ EDGAR --
hr("EDGAR filings")
if (DATA / "edgar_sections.parquet").exists():
    ed = pd.read_parquet(DATA / "edgar_sections.parquet")
    n_mda = ed["mda_text"].notna().sum()
    n_risk = ed["risk_factors_text"].notna().sum()
    print(f"filings processed:        {len(ed):,}")
    print(f"MD&A extracted:           {n_mda:,} ({100 * n_mda / len(ed):.1f}%)  (target 85-90%)")
    print(f"Risk Factors extracted:   {n_risk:,} ({100 * n_risk / len(ed):.1f}%)")
    print(f"  (10-K only:             "
          f"{100 * ed.loc[ed.filing_type == '10-K', 'risk_factors_text'].notna().mean():.1f}% "
          f"— 10-Qs often legitimately omit Item 1A)")
    print(f"avg MD&A tokens:          {ed.loc[ed.mda_text.notna(), 'mda_token_count'].mean():,.0f}")
    print(f"avg Risk tokens:          {ed.loc[ed.risk_factors_text.notna(), 'risk_token_count'].mean():,.0f}")
    coverage["EDGAR"] = ed.loc[ed.mda_text.notna(), "ticker"].nunique() / n_universe
    print("\nsample MD&A openings:")
    for _, r in ed[ed.mda_text.notna()].sample(5, random_state=7).iterrows():
        print(f"  [{r.ticker} {r.filing_type} {r.filing_date}] {r.mda_text[:180]!r}")
elif (DATA / "edgar_index.parquet").exists():
    idx = pd.read_parquet(DATA / "edgar_index.parquet")
    n_dl = sum(1 for _ in (DATA / "edgar_filings").rglob("*.html.gz")) if (DATA / "edgar_filings").exists() else 0
    print(f"index built: {len(idx):,} filings; downloaded so far: {n_dl:,} "
          f"({100 * n_dl / len(idx):.0f}%) — extraction not yet run")
else:
    print("not started")

# -------------------------------------------------------------- Wikipedia --
hr("Wikipedia pageviews")
if (DATA / "wiki_mapping.json").exists():
    mapping = json.loads((DATA / "wiki_mapping.json").read_text())
    matched = {t: v for t, v in mapping.items() if v}
    print(f"mapping attempted:  {len(mapping):,} / {n_universe:,} universe tickers")
    print(f"mapped to articles: {len(matched):,} "
          f"({100 * len(matched) / max(len(mapping), 1):.0f}% of attempted; target 70-80%)")
    methods = pd.Series([v["method"] for v in matched.values()]).value_counts()
    print(f"by method: {methods.to_dict()}")
    if (DATA / "wiki_pageviews.parquet").exists():
        wp = pd.read_parquet(DATA / "wiki_pageviews.parquet")
        print(f"pageview rows: {len(wp):,} across {wp['ticker'].nunique():,} tickers")
        coverage["Wikipedia"] = wp["ticker"].nunique() / n_universe
        print("\nsample series:")
        for t in wp["ticker"].drop_duplicates().sample(3, random_state=7):
            s = wp[wp.ticker == t]
            print(f"  {t}: {s.date.min().date()} .. {s.date.max().date()}, "
                  f"mean {s.pageviews.mean():,.0f} views/day")
else:
    print("not started")

# ----------------------------------------------------------- Google Trends --
hr("Google Trends")
if (DATA / "gtrends_checkpoint.json").exists():
    ck = json.loads((DATA / "gtrends_checkpoint.json").read_text())
    n_done, n_empty = len(ck["done"]), len(ck["empty"])
    attempted = n_done + n_empty + len(ck["failed"])
    note = "complete" if attempted >= n_universe else "pull may still be running"
    print(f"progress: {attempted:,} / {n_universe:,} attempted "
          f"({100 * attempted / n_universe:.0f}%) — {note}")
    print(f"with data: {n_done:,} ({100 * n_done / max(attempted, 1):.0f}% of attempted; "
          f"brief expects 50-60%)")
    print(f"empty/obscure: {n_empty:,}   failed: {len(ck['failed']):,}")
    gt_dir = DATA / "gtrends"
    files = list(gt_dir.glob("*.parquet")) if gt_dir.exists() else []
    if files:
        # "with data" above counts any single non-zero week, which overstates
        # usable coverage: many obscure small-caps have one lone spike in 471
        # weeks. Density is the honest bar for the Session 3 features.
        dense = 0
        for f in files:
            s = pd.read_parquet(f)["search_interest"]
            if (s > 0).mean() > 0.25:
                dense += 1
        print(f"with usable density (non-zero in >25% of weeks): {dense:,} "
              f"({100 * dense / max(attempted, 1):.0f}% of attempted) "
              f"— this is the number comparable to the brief's 50-60%")
        coverage["Google Trends"] = dense / n_universe
        import random

        random.seed(7)
        print("\nsample series:")
        for f in random.sample(files, min(3, len(files))):
            s = pd.read_parquet(f)
            print(f"  {s.ticker.iloc[0]}: {len(s)} weeks, "
                  f"mean interest {s.search_interest.mean():.1f}, "
                  f"max {s.search_interest.max():.0f}")
else:
    print("not started")

# ---------------------------------------------------------------- Patents --
hr("USPTO patents")
if (DATA / "patents.parquet").exists():
    pt = pd.read_parquet(DATA / "patents.parquet")
    ptq = pd.read_parquet(DATA / "patents_quarterly.parquet")
    n_match = pt["ticker"].nunique()
    print(f"patents matched: {len(pt):,} to {n_match:,} tickers "
          f"({100 * n_match / n_universe:.0f}% of universe; brief expects 60-70% "
          f"of patent-holding companies, many small-caps hold none)")
    per_co = ptq.groupby("ticker")["patent_count"].sum()
    print(f"patents per matched company: median {per_co.median():.0f}, "
          f"p75 {per_co.quantile(.75):.0f}, p95 {per_co.quantile(.95):.0f}")
    coverage["Patents"] = n_match / n_universe
    # sector breakdown via SimFin industries
    comp = pd.read_csv(DATA / "simfin" / "us-companies.csv", sep=";",
                       usecols=["Ticker", "IndustryId"], index_col="Ticker")
    ind = pd.read_csv(DATA / "simfin" / "industries.csv", sep=";") if (DATA / "simfin" / "industries.csv").exists() else None
    top = per_co.nlargest(15).index
    print("\nmost-patented companies (industry id):")
    for t in top[:10]:
        iid = comp["IndustryId"].get(t)
        print(f"  {t:8} {per_co[t]:5.0f} patents  (industry {iid})")
else:
    print("not built — needs USPTO ODP API key (env USPTO_ODP_API_KEY) or manual "
          "download of g_patent/g_assignee_disambiguated into data/patentsview/")

# ---------------------------------------------------------------- summary --
hr("Coverage summary (unique universe tickers with usable data)")
for src, cov in coverage.items():
    print(f"  {src:15} {100 * cov:5.1f}%")
print("\nSession 2 validation complete.")
