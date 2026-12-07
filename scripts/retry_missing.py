"""Retry pass for tickers that failed the initial bulk pull (rate-limited).

Detects Yahoo rate-limiting via yfinance's per-ticker error registry
(yfinance reports it per-ticker without raising), sleeps out the throttle
window, and re-attempts the same batch instead of advancing. Chunks saved as
data/price_chunks/batch_1xxx.parquet so assemble_prices() picks them up.
Tickers still empty after this pass are treated as genuinely delisted from
Yahoo (documented survivorship bias).
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
import yfinance.shared as yf_shared

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_equity import CHUNK_DIR, END_DATE, START_DATE, candidate_tickers  # noqa: E402

CKPT = CHUNK_DIR / "retry_checkpoint.json"
BATCH = 50
RATE_LIMIT_SLEEP = 600  # Yahoo throttle windows are long; wait 10 min
MAX_RATE_LIMIT_WAITS = 30  # give up after ~5h of pure throttling


def tickers_with_data() -> set:
    got = set()
    for f in sorted(CHUNK_DIR.glob("batch_*.parquet")):
        df = pd.read_parquet(f)
        if df.empty:
            continue
        c = df["close"]
        got |= set(c.columns[c.notna().any()])
    return got


def rate_limited() -> bool:
    return any(
        "RateLimit" in str(v) or "Too Many Requests" in str(v)
        for v in yf_shared._ERRORS.values()
    )


def main():
    missing = sorted(set(candidate_tickers()) - tickers_with_data())
    print(f"retrying {len(missing)} tickers", flush=True)
    state = json.loads(CKPT.read_text()) if CKPT.exists() else {"done": []}
    batches = [missing[i:i + BATCH] for i in range(0, len(missing), BATCH)]
    throttle_waits = 0

    for i, batch in enumerate(batches):
        if i in state["done"]:
            continue
        out = None
        while True:
            try:
                df = yf.download(batch, start=START_DATE, end=END_DATE, auto_adjust=True,
                                 progress=False, group_by="column", threads=False)
            except Exception as e:  # noqa: BLE001
                print(f"batch {i}: {type(e).__name__}: {e}", flush=True)
                df = None
            if df is not None and not rate_limited():
                if df.empty:
                    out = pd.DataFrame()
                else:
                    lv0 = df.columns.get_level_values(0)
                    out = pd.concat(
                        {"close": df["Close"] if "Close" in lv0 else pd.DataFrame(),
                         "volume": df["Volume"] if "Volume" in lv0 else pd.DataFrame()},
                        axis=1)
                break
            throttle_waits += 1
            if throttle_waits > MAX_RATE_LIMIT_WAITS:
                print("too many throttle waits — exiting; rerun later", flush=True)
                return
            print(f"batch {i}: rate limited (wait #{throttle_waits}), "
                  f"sleeping {RATE_LIMIT_SLEEP}s", flush=True)
            time.sleep(RATE_LIMIT_SLEEP)

        out.to_parquet(CHUNK_DIR / f"batch_{1000 + i:04d}.parquet", compression="snappy")
        state["done"].append(i)
        CKPT.write_text(json.dumps(state))
        n_ok = int(out["close"].notna().any().sum()) if not out.empty else 0
        print(f"batch {i + 1}/{len(batches)}: {n_ok}/{len(batch)} tickers had data", flush=True)
        time.sleep(8)

    print("retry pass complete", flush=True)


if __name__ == "__main__":
    main()
