"""USPTO patent grants per universe company via PatentsView bulk tables.

The PatentsView query API referenced in the project brief was retired in
2025-2026 (legacy api.patentsview.org serves an HTML shell,
search.patentsview.org no longer resolves, the public S3 bulk bucket
returns 403, and bulkdata.uspto.gov is gone). The data now lives on the
USPTO Open Data Portal (data.uspto.gov, dataset `pvgpatdis`), which sits
behind an AWS WAF for browsers and requires a free API key for
programmatic access.

Two ingestion paths (either works):
  1. ODP API — set env var USPTO_ODP_API_KEY (free key from a MyUSPTO
     account at data.uspto.gov) and run `python src/data_patents.py fetch`.
  2. Manual browser download — grab the two granted-patent tables
     `g_patent` and `g_assignee_disambiguated` (tsv/csv, zipped is fine)
     from the ODP PatentsView dataset page and drop them into
     data/patentsview/. The WAF challenge passes in a normal browser.

Then `python src/data_patents.py build`:
  - normalized-exact + blocked-fuzzy (>=0.90) match of disambiguated
    assignee organizations against universe company names,
  - dedup by patent_id (PatentsView can attribute one patent to multiple
    subsidiary assignee spellings),
  - output data/patents.parquet: ticker, grant_date, patent_id — plus
    data/patents_quarterly.parquet: ticker, quarter, patent_count.

CPC classification is intentionally omitted: the g_cpc_current table is
~10GB, none of the 3 patent features uses it, and the validation sector
breakdown uses SimFin industries instead.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
from company_names import clean_name, get_universe_companies  # noqa: E402

PV_DIR = DATA_DIR / "patentsview"
OUTPUT = DATA_DIR / "patents.parquet"
OUTPUT_Q = DATA_DIR / "patents_quarterly.parquet"

ODP_PRODUCT_URL = "https://api.uspto.gov/api/v1/datasets/products/pvgpatdis"
DATE_FROM, DATE_TO = "2015-01-01", "2024-12-31"  # extra year for trailing windows


# ----------------------------------------------------------------- fetch ----

def fetch_via_odp() -> None:
    """Download g_patent and g_assignee_disambiguated via the ODP API."""
    key = os.environ.get("USPTO_ODP_API_KEY")
    if not key:
        raise SystemExit(
            "USPTO_ODP_API_KEY not set. Get a free key at data.uspto.gov "
            "(MyUSPTO account -> API key), or download g_patent and "
            "g_assignee_disambiguated manually into data/patentsview/."
        )
    PV_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"x-api-key": key, "Accept": "application/json"}
    r = requests.get(ODP_PRODUCT_URL, headers=headers, params={"includeFiles": "true"}, timeout=60)
    r.raise_for_status()
    meta = r.json()
    # defensive: dump structure on first run so failures are debuggable
    (PV_DIR / "odp_product_meta.json").write_text(json.dumps(meta, indent=1)[:200000])
    files = (
        meta.get("productFiles")
        or meta.get("files")
        or meta.get("productFileBag", {}).get("fileDataBag", [])
    )
    wanted = [
        f for f in files
        if re.search(r"g_(patent|assignee_disambiguated)[^/]*\.(tsv|csv|zip)",
                     str(f.get("fileName") or f.get("fileNameText") or ""), re.I)
    ]
    if not wanted:
        raise SystemExit(
            f"could not identify g_patent/g_assignee files among {len(files)} "
            f"product files — inspect data/patentsview/odp_product_meta.json"
        )
    for f in wanted:
        name = f.get("fileName") or f.get("fileNameText")
        url = f.get("fileDownloadURI") or f.get("fileDownloadUri") or f.get("url")
        dest = PV_DIR / name
        if dest.exists():
            print(f"cached: {name}", flush=True)
            continue
        print(f"downloading {name} ...", flush=True)
        with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    out.write(chunk)
    print("fetch complete", flush=True)


# ----------------------------------------------------------------- build ----

def _find_table(prefix: str) -> Path:
    pats = list(PV_DIR.glob(f"{prefix}*"))
    if not pats:
        raise SystemExit(
            f"no {prefix}* file in {PV_DIR} — run the fetch stage or download manually"
        )
    return sorted(pats)[-1]


def _read_table(path: Path, usecols: list[str]) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            inner = z.namelist()[0]
            with z.open(inner) as f:
                data = f.read()
        buf = io.BytesIO(data)
        sep = "\t" if inner.endswith(".tsv") else ","
        return pd.read_csv(buf, sep=sep, usecols=usecols, dtype=str, on_bad_lines="skip")
    sep = "\t" if path.suffix == ".tsv" else ","
    return pd.read_csv(path, sep=sep, usecols=usecols, dtype=str, on_bad_lines="skip")


_ORG_STRIP = re.compile(
    r"\b(incorporated|inc|corporation|corp|company|co|limited|ltd|llc|plc|lp|"
    r"holdings?|group|technologies|technology|international|intl|usa|us|"
    r"america|worldwide|global|enterprises?|industries|laboratories|labs|"
    r"pharmaceuticals?|pharma|therapeutics|sciences?|systems?|solutions?)\b\.?",
    re.IGNORECASE,
)


def _norm_org(name: str) -> str:
    """Aggressive normalization for assignee matching."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_core(name: str) -> str:
    """Normalization with legal/generic suffixes removed (blocking key)."""
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", str(name))
    prev = None
    while prev != s:
        prev = s
        s = _ORG_STRIP.sub(" ", s)
    return re.sub(r"\s+", " ", s).lower().strip()


def build() -> None:
    g_patent = _find_table("g_patent")
    g_assignee = _find_table("g_assignee_disambiguated")
    print(f"reading {g_patent.name} / {g_assignee.name}", flush=True)

    pat = _read_table(g_patent, ["patent_id", "patent_date"])
    pat = pat.dropna()
    pat = pat[(pat["patent_date"] >= DATE_FROM) & (pat["patent_date"] <= DATE_TO)]
    asg = _read_table(g_assignee, ["patent_id", "disambig_assignee_organization"])
    asg = asg.dropna().rename(columns={"disambig_assignee_organization": "org"})
    print(f"{len(pat):,} patents in window, {len(asg):,} assignee rows", flush=True)

    df = asg.merge(pat, on="patent_id", how="inner")
    df["org_norm"] = df["org"].map(_norm_org)

    companies = get_universe_companies()
    companies = companies[companies["name"].notna()]
    uni_norm = {t: _norm_org(n) for t, n in companies["name"].items()}
    uni_core = {t: _norm_core(n) for t, n in companies["name"].items()}
    uni_clean_norm = {t: _norm_org(c) for t, c in companies["clean"].items()}

    # pass 1: exact on normalized full/clean name
    org_to_ticker: dict[str, str] = {}
    for t in companies.index:
        for key in (uni_norm[t], uni_clean_norm[t]):
            if key and key not in org_to_ticker:
                org_to_ticker[key] = t

    orgs = df[["org", "org_norm"]].drop_duplicates("org_norm")
    orgs["ticker"] = orgs["org_norm"].map(org_to_ticker)
    n_exact = orgs["ticker"].notna().sum()

    # pass 2: blocked fuzzy on suffix-stripped core names (block = first word)
    blocks: dict[str, list[tuple[str, str]]] = {}
    for t, core in uni_core.items():
        if core:
            blocks.setdefault(core.split()[0], []).append((t, core))
    unmatched = orgs[orgs["ticker"].isna()].copy()
    fuzzy_map = {}
    for org_norm in unmatched["org_norm"]:
        core = _norm_core(org_norm)
        if not core:
            continue
        first = core.split()[0]
        best, best_score = None, 0.0
        for t, ucore in blocks.get(first, []):
            score = SequenceMatcher(None, core, ucore).ratio()
            if score > best_score:
                best, best_score = t, score
        if best is not None and best_score >= 0.90:
            fuzzy_map[org_norm] = best
    orgs.loc[orgs["ticker"].isna(), "ticker"] = unmatched["org_norm"].map(fuzzy_map)
    print(f"assignee match: {n_exact:,} exact, {len(fuzzy_map):,} fuzzy "
          f"of {len(orgs):,} unique orgs", flush=True)

    df = df.merge(orgs[["org_norm", "ticker"]], on="org_norm", how="inner")
    df = df.dropna(subset=["ticker"])
    # dedup: one patent may appear under several subsidiary spellings
    df = df.sort_values("patent_date").drop_duplicates(subset=["patent_id"], keep="first")
    out = df[["ticker", "patent_date", "patent_id"]].rename(columns={"patent_date": "grant_date"})
    out["grant_date"] = pd.to_datetime(out["grant_date"])
    out.to_parquet(OUTPUT, compression="snappy", index=False)

    q = (
        out.assign(quarter=out["grant_date"].dt.to_period("Q").astype(str))
        .groupby(["ticker", "quarter"])
        .size()
        .rename("patent_count")
        .reset_index()
    )
    q.to_parquet(OUTPUT_Q, compression="snappy", index=False)
    print(
        f"{OUTPUT.name}: {len(out):,} patents, {out['ticker'].nunique()} tickers "
        f"({100 * out['ticker'].nunique() / len(companies):.0f}% of universe)",
        flush=True,
    )


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "build"
    if stage == "fetch":
        fetch_via_odp()
    elif stage == "build":
        build()
    else:
        raise SystemExit(f"unknown stage: {stage}")
