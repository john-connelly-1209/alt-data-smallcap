"""Universe company names, cleaned for matching against external sources.

Single source of truth for ticker -> (company name, clean name, CIK) used by
the Google Trends, Wikipedia, patents, and EDGAR clients.
"""

from __future__ import annotations

import re

import pandas as pd

from data_equity import DATA_DIR, SIMFIN_DIR

_SUFFIXES = (
    r"\b(incorporated|inc|corporation|corp|company|co|limited|ltd|llc|plc|"
    r"holdings?|hldgs?|group|lp|l\.p\.|sa|s\.a\.|nv|n\.v\.|ag|se|as|asa|ab|"
    r"oyj|spa|s\.p\.a\.)\b\.?"
)


def clean_name(name: str) -> str:
    """Strip legal suffixes and normalize case/whitespace for search queries."""
    s = str(name).strip()
    s = re.sub(r"/[A-Z]{1,3}/?\s*$", " ", s)  # SEC state-of-incorporation tag, e.g. "/DE/"
    s = re.sub(r"[,\.]", " ", s)
    # remove trailing legal suffixes repeatedly (e.g. "X Holdings Inc")
    prev = None
    while prev != s:
        prev = s
        s = re.sub(_SUFFIXES + r"\s*$", "", s, flags=re.IGNORECASE).strip()
        s = s.rstrip("&-, ")  # dangling connector after a stripped suffix ("Levi Strauss &")
    s = re.sub(r"^the\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s.title() if s.isupper() else s


def base_symbol(ticker: str) -> str:
    """SimFin ticker -> exchange symbol (strip _delisted/_old suffixes)."""
    return re.sub(r"_(delisted|old)$", "", ticker)


def get_universe_companies() -> pd.DataFrame:
    """DataFrame indexed by SimFin ticker: name, clean, symbol, cik.

    Covers every ticker that is ever in_universe.
    """
    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    members = sorted(set(uni.loc[uni["in_universe"], "ticker"]))
    comp = pd.read_csv(SIMFIN_DIR / "us-companies.csv", sep=";", index_col="Ticker")
    comp = comp[~comp.index.duplicated()]
    out = pd.DataFrame(index=pd.Index(members, name="ticker"))
    out["name"] = comp["Company Name"].reindex(members)
    out["clean"] = out["name"].map(lambda x: clean_name(x) if pd.notna(x) else x)
    out["symbol"] = [base_symbol(t) for t in members]
    out["cik"] = comp["CIK"].reindex(members)
    out["summary"] = comp["Business Summary"].reindex(members)
    return out


if __name__ == "__main__":
    df = get_universe_companies()
    print(df.head(10).to_string())
    print(f"\n{len(df)} companies, {df['name'].notna().sum()} with names, "
          f"{df['cik'].notna().sum()} with CIK")
