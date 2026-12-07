"""Wikipedia pageview client: ticker -> article mapping + daily pageviews.

Mapping strategy per company (recorded in data/wiki_mapping.json with the
method used, for QA):
  1. exact  — REST summary lookup on the cleaned company name (follows
              redirects), accepted when the page description looks like a
              company (keyword test) or the title closely matches.
  2. search — MediaWiki search API top hits, accepted when title similarity
              >= 0.80 AND the snippet/description passes the company test.
Unmapped companies get NaN features downstream — expected for obscure
small-caps (brief anticipates ~70-80% match rate).

Pageviews: Wikimedia REST per-article daily endpoint, whole 2016-2024 range
in one request per article. Cached per company in data/wikipedia/, assembled
into data/wiki_pageviews.parquet (date, ticker, pageviews).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
from company_names import clean_name, get_universe_companies  # noqa: E402

WIKI_DIR = DATA_DIR / "wikipedia"
MAPPING_FILE = DATA_DIR / "wiki_mapping.json"
OUTPUT = DATA_DIR / "wiki_pageviews.parquet"

HEADERS = {
    "User-Agent": os.environ.get(
        "WIKI_USER_AGENT", "ResearchProject/1.0 (your-email@example.com) alt-data-research"
    )
}
START, END = "20160101", "20241231"

_COMPANY_WORDS = (
    "company", "corporation", "conglomerate", "manufacturer", "retailer",
    "bank", "insurer", "insurance", "provider", "firm", "holding",
    "producer", "operator", "brand", "utility", "reit", "investment",
    "pharmaceutical", "biotechnology", "biopharmaceutical", "technology",
    "software", "developer", "operator", "chain", "franchise", "airline",
    "carrier", "distributor", "supplier", "brewer", "restaurant",
)


def _is_company_desc(text: str | None) -> bool:
    if not text:
        return False
    t = text.lower()
    return any(w in t for w in _COMPANY_WORDS)


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _rest_summary(title: str, session: requests.Session) -> dict | None:
    url = ("https://en.wikipedia.org/api/rest_v1/page/summary/"
           + urllib.parse.quote(title.replace(" ", "_"), safe=""))
    try:
        r = session.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def _search(query: str, session: requests.Session, limit: int = 5) -> list[dict]:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": limit, "format": "json",
    }
    try:
        r = session.get(url, params=params, headers=HEADERS, timeout=20)
        if r.status_code == 200:
            return r.json().get("query", {}).get("search", [])
    except requests.RequestException:
        pass
    return []


_GENERIC_WORDS = frozenset(
    "company companies corporation products services group holdings business "
    "provides operates engaged based united states american offers markets "
    "through segment segments customers other include including".split()
)


def _summary_overlap(extract: str, biz_summary: str | None) -> int:
    """Count distinctive business-summary words appearing in the article."""
    if not biz_summary or not extract:
        return 0
    words = {
        w for w in re.findall(r"[a-z]{5,}", str(biz_summary).lower())
        if w not in _GENERIC_WORDS
    }
    ex = extract.lower()
    return sum(1 for w in words if w in ex)


def _title_matches(title: str, clean: str) -> bool:
    """Title similarity gate: fuzzy >= 0.75, or the title's words are a
    leading subset of the company name (article 'AbCellera' for company
    'AbCellera Biologics')."""
    t = clean_name(title)
    if _sim(t, clean) >= 0.75:
        return True
    t_words = t.lower().split()
    c_words = clean.lower().split()
    return bool(t_words) and c_words[: len(t_words)] == t_words


def _verify(s: dict, clean: str, biz_summary: str | None) -> bool:
    """Accept an article summary as this company's page."""
    title = re.sub(r"\s*\((company|corporation|firm)\)\s*$", "", s["title"])
    if not _title_matches(title, clean):
        return False
    desc = f"{s.get('description', '')} {s.get('extract', '')[:400]}"
    if not _is_company_desc(desc):
        return False
    # single-word names are ambiguity-prone (Root the plant, ROOT the
    # software): additionally require overlap with the business summary
    if len(clean.split()) == 1:
        return _summary_overlap(desc, biz_summary) >= 2
    return True


def map_company(
    name: str, clean: str, session: requests.Session, biz_summary: str | None = None
) -> tuple[str, str] | None:
    """Returns (article_title, method) or None."""
    # 1) direct lookup: disambiguated "(company)" title first, then the
    #    cleaned and raw names
    for candidate in dict.fromkeys([f"{clean} (company)", clean, name]):
        s = _rest_summary(candidate, session)
        if s and s.get("type") == "standard" and _verify(s, clean, biz_summary):
            return s["title"], "exact"
    # 2) search API
    for hit in _search(clean, session):
        if not _title_matches(hit["title"], clean):
            continue
        s = _rest_summary(hit["title"], session)
        if s and s.get("type") == "standard" and _verify(s, clean, biz_summary):
            return s["title"], "search"
    return None


def build_mapping() -> dict:
    session = requests.Session()
    companies = get_universe_companies()
    mapping = json.loads(MAPPING_FILE.read_text()) if MAPPING_FILE.exists() else {}
    todo = [t for t in companies.index if t not in mapping]
    print(f"mapping {len(todo)} companies ({len(mapping)} cached)", flush=True)
    for n, ticker in enumerate(todo):
        row = companies.loc[ticker]
        if pd.isna(row["name"]):
            mapping[ticker] = None
        else:
            res = map_company(row["name"], row["clean"], session, row.get("summary"))
            mapping[ticker] = {"article": res[0], "method": res[1]} if res else None
        if (n + 1) % 50 == 0:
            ok = sum(1 for v in mapping.values() if v)
            print(f"  {n + 1}/{len(todo)} mapped so far, {ok} matches", flush=True)
            MAPPING_FILE.write_text(json.dumps(mapping, indent=0))
        time.sleep(0.15)
    MAPPING_FILE.write_text(json.dumps(mapping, indent=0))
    ok = sum(1 for v in mapping.values() if v)
    print(f"mapping done: {ok}/{len(mapping)} matched ({100 * ok / len(mapping):.0f}%)", flush=True)
    return mapping


def pull_pageviews() -> None:
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(MAPPING_FILE.read_text())
    session = requests.Session()
    todo = {t: v["article"] for t, v in mapping.items()
            if v and not (WIKI_DIR / f"{t}.parquet").exists()}
    print(f"pulling pageviews for {len(todo)} articles", flush=True)
    for n, (ticker, article) in enumerate(todo.items()):
        quoted = urllib.parse.quote(article.replace(" ", "_"), safe="")
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
               f"en.wikipedia/all-access/all-agents/{quoted}/daily/{START}/{END}")
        items = None
        for attempt in range(4):
            try:
                r = session.get(url, headers=HEADERS, timeout=30)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            if r.status_code != 200:
                break  # 404 = article has no pageview data
            try:
                items = r.json().get("items", [])
            except ValueError:
                time.sleep(5)
                continue
            break
        if not items:
            continue
        df = pd.DataFrame(
            {
                "date": [pd.Timestamp(i["timestamp"][:8]) for i in items],
                "ticker": ticker,
                "pageviews": [i["views"] for i in items],
            }
        )
        df.to_parquet(WIKI_DIR / f"{ticker}.parquet", index=False)
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(todo)}", flush=True)
        time.sleep(0.05)
    assemble()


def assemble() -> None:
    files = sorted(WIKI_DIR.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(OUTPUT, compression="snappy", index=False)
    print(f"{OUTPUT.name}: {len(df):,} rows, {df['ticker'].nunique()} tickers", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("map", "all"):
        build_mapping()
    if stage in ("pull", "all"):
        pull_pageviews()
