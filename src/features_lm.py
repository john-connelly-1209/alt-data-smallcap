"""Loughran-McDonald bag-of-words sentiment on the extracted MD&A text.

A zero-cost EDGAR signal, standing in for the deferred LLM scoring. For each
10-K/10-Q the MD&A is scored with the Loughran-McDonald finance-specific
positive/negative word lists (via pysentiment2), and the tone is

    lm_tone = (pos - neg) / (pos + neg)

bounded in [-1, 1] and independent of document length. Filings are public at
filing_date, so a plain as-of sample onto the monthly grid is leak-safe -- the
same treatment features_alt gives the (funded) LLM EDGAR scores.

One feature is produced, `lm_sentiment`, so its marginal IC is directly
comparable to the nine free alt-data features. If the LLM scoring is ever
funded, `edgar_sentiment` becomes the richer version of exactly this signal and
the comparison in the writeup quantifies what the money would buy.

Run `python src/features_lm.py` to build data/lm_sentiment.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402

OUT_PATH = DATA_DIR / "lm_sentiment.parquet"
CHUNK_DIR = DATA_DIR / "lm_chunks"
MDA_CHARS = 20000  # first ~20k chars ~= the MD&A body; matches the LLM prompt's cap intent
CHUNK_SIZE = 2000  # filings per checkpointed chunk

_LM = None  # per-worker lazy singleton (the LM word sets load once per process)


def _score_one(txt: str) -> tuple[float, int, int]:
    global _LM
    if _LM is None:
        import pysentiment2 as ps
        _LM = ps.LM()
    sc = _LM.get_score(_LM.tokenize(str(txt)[:MDA_CHARS]))
    p, n = int(sc["Positive"]), int(sc["Negative"])
    tot = p + n
    return ((p - n) / tot if tot else np.nan, p, n)


def score_filings(n_jobs: int = 8) -> pd.DataFrame:
    """Score every MD&A, checkpointed in chunks and parallelised across processes.

    Tokenising 88k filings single-threaded is the bottleneck; a process pool
    cuts it to well under an hour. Each CHUNK_SIZE block writes its own parquet
    to lm_chunks/, so an interrupted run resumes by skipping finished chunks.
    """
    from concurrent.futures import ProcessPoolExecutor

    CHUNK_DIR.mkdir(exist_ok=True)
    e = pd.read_parquet(DATA_DIR / "edgar_sections.parquet",
                        columns=["ticker", "filing_date", "filing_type", "mda_text"])
    e = e[e["mda_text"].notna() & (e["mda_text"].str.len() > 200)].reset_index(drop=True)
    n = len(e)
    chunks = [(i, min(i + CHUNK_SIZE, n)) for i in range(0, n, CHUNK_SIZE)]
    todo = [(a, b) for a, b in chunks if not (CHUNK_DIR / f"lm_{a:06d}.parquet").exists()]
    print(f"scoring {n:,} filings in {len(chunks)} chunks "
          f"({len(chunks) - len(todo)} already done), {n_jobs} workers", flush=True)

    for ci, (a, b) in enumerate(todo):
        texts = e["mda_text"].values[a:b]
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            res = list(ex.map(_score_one, texts, chunksize=50))
        block = e.iloc[a:b][["ticker", "filing_date", "filing_type"]].copy()
        block["lm_sentiment"] = [r[0] for r in res]
        block["lm_pos"] = [r[1] for r in res]
        block["lm_neg"] = [r[2] for r in res]
        block.to_parquet(CHUNK_DIR / f"lm_{a:06d}.parquet", index=False)
        if (ci + 1) % 5 == 0 or ci == len(todo) - 1:
            print(f"  chunk {ci + 1}/{len(todo)}  (rows {b:,}/{n:,})", flush=True)

    return assemble()


def assemble() -> pd.DataFrame:
    files = sorted(CHUNK_DIR.glob("lm_*.parquet"))
    out = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    out["filing_date"] = pd.to_datetime(out["filing_date"])
    out = out.dropna(subset=["lm_sentiment"]).reset_index(drop=True)
    out.to_parquet(OUT_PATH, compression="snappy", index=False)
    print(f"saved {OUT_PATH.name}: {len(out):,} scored filings, "
          f"mean tone {out['lm_sentiment'].mean():+.3f}", flush=True)
    return out


def lm_feature(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Wide (date x ticker) `lm_sentiment`, latest filing on or before each date."""
    if not OUT_PATH.exists():
        raise FileNotFoundError(f"{OUT_PATH} missing — run `python src/features_lm.py` first")
    df = pd.read_parquet(OUT_PATH)
    wide = df.pivot_table(index="filing_date", columns="ticker",
                          values="lm_sentiment", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().reindex(dates, method="ffill")


if __name__ == "__main__":
    score_filings()
