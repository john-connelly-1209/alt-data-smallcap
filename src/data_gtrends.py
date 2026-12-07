"""Google Trends search-interest client with rate limiting and checkpointing.

Query strategy (deviation from the project brief, documented): the brief
suggested 6-month windows for weekly granularity, but Google returns weekly
data for any timeframe <= 5 years. Two 5-year windows with a 1-year overlap
cover 2016-2024 at weekly granularity in 2 requests per company instead of
18, cutting the pull from ~3 nights to ~1. The second window is rescaled
onto the first via the median ratio over the overlap weeks, so
within-company changes (the features that matter) are consistent across the
seam. Levels remain query-normalized 0-100 per company — only meaningful
cross-sectionally as ranks, as the brief notes.

Rate limiting: 5s between requests; on HTTP 429 exponential backoff
(30/60/120/240s). Progress is checkpointed per company to
data/gtrends_checkpoint.json and per-company raw series cached in
data/gtrends/, so the pull resumes cleanly across restarts.

Companies whose search interest is all-zero/empty (too obscure for Google
Trends) are recorded as covered-but-empty; they become NaN features.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from data_equity import DATA_DIR  # noqa: E402
from company_names import get_universe_companies  # noqa: E402

GT_DIR = DATA_DIR / "gtrends"
CHECKPOINT = DATA_DIR / "gtrends_checkpoint.json"
OUTPUT = DATA_DIR / "gtrends.parquet"

WINDOWS = ["2016-01-01 2020-12-31", "2020-01-01 2024-12-31"]
DELAY = 5.0
BACKOFFS = [30, 60, 120, 240]

# Minimum fraction of weeks with non-zero search interest for a ticker's series
# to be usable as a feature. A ticker "has data" if any single week is non-zero,
# which is a near-meaningless bar: at the 25th percentile a series has 17
# non-zero weeks out of 471, i.e. a flat line with occasional blips. Spike
# features (latest week > 2x trailing 4-week mean) fire on pure noise there.
# At 0.25 the usable count is ~56% of attempted, matching the brief's
# expected 50-60% coverage.
MIN_DENSITY = 0.25


def _load_ckpt() -> dict:
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text())
    return {"done": [], "empty": [], "failed": {}}


def _save_ckpt(ck: dict) -> None:
    CHECKPOINT.write_text(json.dumps(ck))


def _fetch_window(pytrends, name: str, window: str) -> pd.Series | None:
    """One keyword, one timeframe. Returns weekly series or None on failure."""
    from pytrends.exceptions import TooManyRequestsError

    for i, backoff in enumerate([0] + BACKOFFS):
        if backoff:
            time.sleep(backoff)
        try:
            pytrends.build_payload([name], timeframe=window, geo="US")
            df = pytrends.interest_over_time()
            if df.empty or name not in df.columns:
                return pd.Series(dtype=float)
            return df[name].astype(float)
        except TooManyRequestsError:
            print(f"  429 on '{name}' ({window}), backoff #{i + 1}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  error on '{name}' ({window}): {type(e).__name__}: {e}", flush=True)
            return None
    return None


def _stitch(w1: pd.Series, w2: pd.Series) -> pd.Series:
    """Rescale w2 onto w1's scale using the overlap, then combine."""
    if w1.empty and w2.empty:
        return pd.Series(dtype=float)
    if w1.empty:
        return w2
    if w2.empty:
        return w1
    overlap = w1.index.intersection(w2.index)
    both = pd.DataFrame({"a": w1.reindex(overlap), "b": w2.reindex(overlap)})
    both = both[(both["a"] > 0) & (both["b"] > 0)]
    scale = (both["a"] / both["b"]).median() if len(both) >= 4 else 1.0
    w2s = w2 * scale
    combined = pd.concat([w1[~w1.index.isin(w2.index)], w2s]).sort_index()
    return combined


def pull_all() -> None:
    from pytrends.request import TrendReq

    GT_DIR.mkdir(parents=True, exist_ok=True)
    companies = get_universe_companies()
    companies = companies[companies["clean"].notna()]
    ck = _load_ckpt()
    skip = set(ck["done"]) | set(ck["empty"])
    todo = [t for t in companies.index if t not in skip]
    print(f"{len(todo)} companies to pull ({len(ck['done'])} done, "
          f"{len(ck['empty'])} empty so far)", flush=True)

    pytrends = TrendReq(hl="en-US", tz=300, timeout=(10, 30))
    for n, ticker in enumerate(todo):
        name = companies.loc[ticker, "clean"]
        series = []
        ok = True
        for window in WINDOWS:
            s = _fetch_window(pytrends, name, window)
            time.sleep(DELAY)
            if s is None:
                ok = False
                break
            series.append(s)
        if not ok:
            ck["failed"][ticker] = "fetch_error"
            _save_ckpt(ck)
            continue
        combined = _stitch(series[0], series[1])
        if combined.empty or (combined == 0).all():
            ck["empty"].append(ticker)
        else:
            out = combined.rename("search_interest").rename_axis("date").reset_index()
            out.insert(1, "ticker", ticker)
            out.to_parquet(GT_DIR / f"{ticker}.parquet", index=False)
            ck["done"].append(ticker)
        ck["failed"].pop(ticker, None)
        _save_ckpt(ck)
        if (n + 1) % 20 == 0:
            print(f"progress: {n + 1}/{len(todo)} this run "
                  f"({len(ck['done'])} with data, {len(ck['empty'])} empty)", flush=True)

    assemble()


def assemble() -> None:
    files = sorted(GT_DIR.glob("*.parquet"))
    if not files:
        print("no gtrends data yet", flush=True)
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Raw series are kept in full; density is carried as a column so the floor
    # stays a modelling decision (see load_gtrends) rather than a lossy pull.
    density = df.groupby("ticker")["search_interest"].transform(lambda s: (s > 0).mean())
    df["density"] = density.astype(float)
    df.to_parquet(OUTPUT, compression="snappy", index=False)
    n_dense = df.loc[df["density"] > MIN_DENSITY, "ticker"].nunique()
    print(f"assembled {OUTPUT.name}: {len(df):,} rows, {df['ticker'].nunique()} tickers "
          f"({n_dense} above the {MIN_DENSITY:.0%} density floor)", flush=True)


def load_gtrends(min_density: float = MIN_DENSITY) -> pd.DataFrame:
    """Google Trends series usable as features.

    Drops tickers whose search interest is non-zero in <= `min_density` of
    weeks. Those series are too sparse to support the trailing-average and
    spike features, and would otherwise contribute noise rather than NaN.
    Pass min_density=0 to get every series that was pulled.
    """
    df = pd.read_parquet(OUTPUT)
    if "density" not in df.columns:  # parquet from a pre-floor run
        df["density"] = df.groupby("ticker")["search_interest"].transform(
            lambda s: (s > 0).mean()).astype(float)
    return df[df["density"] > min_density].drop(columns="density").reset_index(drop=True)


if __name__ == "__main__":
    pull_all()
