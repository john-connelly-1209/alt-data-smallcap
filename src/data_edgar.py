"""SEC EDGAR filing download and MD&A / Risk Factors section extraction.

Three stages, each independently checkpointed and resumable:

  index    build the 10-K/10-Q filing index for all universe companies via
           the SEC submissions API (1-2 requests per company)
           -> data/edgar_index.parquet
  download fetch each filing's primary document, gzip-cached under
           data/edgar_filings/{cik}/{accession}.html.gz (threaded,
           rate-limited under the SEC's 10 req/s)
  extract  parse cached filings with BeautifulSoup (multiprocessing pool),
           regex-segment by "Item N" headings, keep MD&A (Item 7 in 10-K,
           Item 2 in 10-Q) and Risk Factors (Item 1A)
           -> data/edgar_sections.parquet

LLM scoring of the extracted sections is a funded stretch goal (~$825,
deferred) — this module only prepares the text.

CIK source: SimFin companies file (covers 3,493/3,494 universe tickers),
cross-checked against SEC's company_tickers.json for missing/stale CIKs.

Usage: python src/data_edgar.py {index|download|extract}
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
from company_names import get_universe_companies  # noqa: E402

FILINGS_DIR = DATA_DIR / "edgar_filings"
INDEX_FILE = DATA_DIR / "edgar_index.parquet"
SECTIONS_FILE = DATA_DIR / "edgar_sections.parquet"
SECTION_CHUNK_DIR = DATA_DIR / "edgar_section_chunks"

USER_AGENT = os.environ.get("SEC_USER_AGENT", "ResearchProject your-email@example.com")
HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
DATE_FROM, DATE_TO = "2016-01-01", "2024-12-31"
FORMS = {"10-K", "10-Q"}
MAX_RPS = 8.0  # stay under the SEC's 10 req/s

_rate_lock = threading.Lock()
_last_request = [0.0]


def _throttle():
    with _rate_lock:
        wait = _last_request[0] + 1.0 / MAX_RPS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()


def _get(url: str, session: requests.Session, retries: int = 4):
    for attempt in range(retries):
        _throttle()
        try:
            r = session.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 429):
                time.sleep(10 * (2 ** attempt))
                continue
            return None  # 404 etc.
        except requests.RequestException:
            time.sleep(5 * (2 ** attempt))
    return None


# ---------------------------------------------------------------- index ----

def _sec_ticker_cik_map(session: requests.Session) -> dict[str, int]:
    r = _get("https://www.sec.gov/files/company_tickers.json", session)
    data = r.json()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


def build_index() -> pd.DataFrame:
    session = requests.Session()
    companies = get_universe_companies()
    sec_map = _sec_ticker_cik_map(session)

    rows = []
    done_ciks = set()
    n_no_cik = 0
    for i, (ticker, row) in enumerate(companies.iterrows()):
        cik = row["cik"]
        if pd.isna(cik):
            cik = sec_map.get(row["symbol"].upper())
        if cik is None or pd.isna(cik):
            n_no_cik += 1
            continue
        cik = int(cik)
        if cik in done_ciks:
            continue  # share classes of the same filer
        done_ciks.add(cik)

        url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
        r = _get(url, session)
        if r is None:
            print(f"  submissions fetch failed for {ticker} (CIK {cik})", flush=True)
            continue
        data = r.json()
        batches = [data["filings"]["recent"]]
        for extra in data["filings"].get("files", []):
            r2 = _get(f"https://data.sec.gov/submissions/{extra['name']}", session)
            if r2 is not None:
                batches.append(r2.json())
        for b in batches:
            df = pd.DataFrame(
                {
                    "form": b["form"],
                    "filing_date": b["filingDate"],
                    "accession": b["accessionNumber"],
                    "primary_doc": b["primaryDocument"],
                }
            )
            df = df[df["form"].isin(FORMS)]
            df = df[(df["filing_date"] >= DATE_FROM) & (df["filing_date"] <= DATE_TO)]
            if not df.empty:
                df["ticker"] = ticker
                df["cik"] = cik
                rows.append(df)
        if (i + 1) % 200 == 0:
            print(f"index progress: {i + 1}/{len(companies)} companies, "
                  f"{sum(len(x) for x in rows):,} filings so far", flush=True)

    index = pd.concat(rows, ignore_index=True)
    index = index.drop_duplicates(subset=["cik", "accession"])
    index.to_parquet(INDEX_FILE, compression="snappy", index=False)
    print(f"index: {len(index):,} filings from {index['cik'].nunique():,} filers "
          f"({n_no_cik} tickers had no CIK)", flush=True)
    return index


# ------------------------------------------------------------- download ----

def _filing_path(cik: int, accession: str) -> Path:
    return FILINGS_DIR / str(cik) / f"{accession.replace('-', '')}.html.gz"


def _download_one(row, session: requests.Session) -> bool:
    path = _filing_path(row.cik, row.accession)
    if path.exists():
        return True
    acc = row.accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{row.cik}/{acc}/{row.primary_doc}"
    r = _get(url, session)
    if r is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(r.content)
    return True


def download_all() -> None:
    index = pd.read_parquet(INDEX_FILE)
    todo = [row for row in index.itertuples() if not _filing_path(row.cik, row.accession).exists()]
    print(f"{len(todo):,} filings to download ({len(index) - len(todo):,} cached)", flush=True)
    n_fail = 0
    session_pool = [requests.Session() for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_download_one, row, session_pool[i % 8]): row
            for i, row in enumerate(todo)
        }
        for n, fut in enumerate(as_completed(futures)):
            if not fut.result():
                n_fail += 1
            if (n + 1) % 1000 == 0:
                print(f"download progress: {n + 1:,}/{len(todo):,} ({n_fail} failures)", flush=True)
    print(f"download complete: {len(todo) - n_fail:,} ok, {n_fail} failed", flush=True)


# -------------------------------------------------------------- extract ----

_ITEM_RE = re.compile(
    r"(?:^|[\n\.\;])\s{0,8}item\s+(\d{1,2}a?)\s*[\.\:\-–—]", re.IGNORECASE
)
_WS_RE = re.compile(r"[ \t\xa0]+")


def _html_to_text(raw: bytes) -> str:
    import warnings

    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = _WS_RE.sub(" ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text


def _segment_items(text: str) -> dict[str, str]:
    """Split filing text by 'Item N' headings; keep the longest occurrence
    of each item (TOC entries and cross-references produce short segments)."""
    matches = list(_ITEM_RE.finditer(text))
    segments: dict[str, str] = {}
    for m, nxt in zip(matches, matches[1:] + [None]):
        item = m.group(1).lower()
        end = nxt.start() if nxt else len(text)
        seg = text[m.end():end].strip()
        if item not in segments or len(seg) > len(segments[item]):
            segments[item] = seg
    return segments


def extract_one(args) -> dict:
    cik, accession, ticker, form, filing_date = args
    out = {
        "ticker": ticker, "cik": cik, "filing_date": filing_date,
        "filing_type": form, "accession": accession,
        "mda_text": None, "risk_factors_text": None,
        "mda_token_count": 0, "risk_token_count": 0,
    }
    path = _filing_path(cik, accession)
    if not path.exists():
        return out
    try:
        with gzip.open(path, "rb") as f:
            raw = f.read()
        text = _html_to_text(raw)
        segs = _segment_items(text)
        mda = segs.get("7") if form == "10-K" else segs.get("2")
        risk = segs.get("1a")
        # a real section is at least ~1,500 chars; shorter is a TOC artifact
        if mda and len(mda) > 1500:
            out["mda_text"] = mda[:60000]
            out["mda_token_count"] = len(mda) // 4
        if risk and len(risk) > 1500:
            out["risk_factors_text"] = risk[:60000]
            out["risk_token_count"] = len(risk) // 4
    except Exception:  # noqa: BLE001 - one bad filing must not kill the run
        pass
    return out


def extract_all(workers: int = 8) -> None:
    from multiprocessing import Pool

    SECTION_CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(INDEX_FILE)
    done_chunks = {int(p.stem.split("_")[1]) for p in SECTION_CHUNK_DIR.glob("chunk_*.parquet")}
    args = [
        (row.cik, row.accession, row.ticker, row.form, row.filing_date)
        for row in index.itertuples()
    ]
    chunk_size = 2000
    chunks = [args[i:i + chunk_size] for i in range(0, len(args), chunk_size)]
    print(f"extracting {len(args):,} filings in {len(chunks)} chunks "
          f"({len(done_chunks)} chunks already done)", flush=True)
    with Pool(workers) as pool:
        for ci, chunk in enumerate(chunks):
            if ci in done_chunks:
                continue
            results = pool.map(extract_one, chunk, chunksize=25)
            pd.DataFrame(results).to_parquet(
                SECTION_CHUNK_DIR / f"chunk_{ci:04d}.parquet", compression="snappy", index=False
            )
            n_mda = sum(1 for r in results if r["mda_text"])
            print(f"chunk {ci + 1}/{len(chunks)}: {n_mda}/{len(chunk)} with MD&A", flush=True)
    assemble_sections()


def assemble_sections() -> None:
    files = sorted(SECTION_CHUNK_DIR.glob("chunk_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(SECTIONS_FILE, compression="snappy", index=False)
    print(
        f"{SECTIONS_FILE.name}: {len(df):,} filings, "
        f"MD&A {100 * df['mda_text'].notna().mean():.1f}%, "
        f"Risk {100 * df['risk_factors_text'].notna().mean():.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "index"
    if stage == "index":
        build_index()
    elif stage == "download":
        download_all()
    elif stage == "extract":
        extract_all()
    else:
        raise SystemExit(f"unknown stage: {stage}")
