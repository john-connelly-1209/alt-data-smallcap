"""Arbitrate constant-level share-count mismatches with yfinance ground truth.

Suspects: tickers whose repaired daily shares disagree with income-statement
shares by >2x as a constant ratio. Either side can be wrong (daily has
share-class gaps like MKC; income has unit errors like VHI). For each
suspect, compare SimFin's most recent daily shares (full file, ~today)
against yfinance's current sharesOutstanding:
- agree within 2x  -> SimFin daily is fine (income was wrong); no action
- disagree         -> scale factor = yf / simfin_last, applied to the whole
                      repaired series (level fix, preserves variation)
- no yf data (delisted) -> uncorrectable; recorded for documentation

Output: data/shares_scale_fix.json {ticker: multiplier}, consumed by
data_equity.load_corrected_shares().
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_equity import DATA_DIR, SIMFIN_DIR, load_corrected_shares, load_price_matrices  # noqa: E402

OUT = DATA_DIR / "shares_scale_fix.json"


def main():
    sh = load_corrected_shares(apply_scale_fix=False)
    inc = pd.read_csv(
        SIMFIN_DIR / "us-income-quarterly.csv",
        sep=";",
        usecols=["Ticker", "Report Date", "Shares (Basic)", "Shares (Diluted)"],
    )
    inc["ref"] = inc["Shares (Basic)"].fillna(inc["Shares (Diluted)"])
    inc["Report Date"] = pd.to_datetime(inc["Report Date"], errors="coerce")
    inc = inc.dropna(subset=["ref", "Report Date"])
    inc = inc[inc["ref"] > 0]
    ref = inc.pivot_table(index="Report Date", columns="Ticker", values="ref", aggfunc="last")
    ref = ref.reindex(sh.index.union(ref.index)).ffill().reindex(sh.index).reindex(columns=sh.columns)
    ratio = (sh / ref).median()

    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    members = set(uni.loc[uni["in_universe"], "ticker"])
    suspects = sorted(
        t for t, r in ratio.items() if pd.notna(r) and (r < 0.5 or r > 2.0) and t in members
    )
    print(f"{len(suspects)} in-universe suspects to arbitrate", flush=True)

    full_shares = load_price_matrices(trim=False)["shares"]
    fixes, no_data, agree = {}, [], []
    for i, t in enumerate(suspects):
        simfin_last = full_shares[t].dropna()
        if simfin_last.empty:
            no_data.append(t)
            continue
        simfin_last = simfin_last.iloc[-1]
        yf_shares = None
        for attempt in range(3):
            try:
                yf_shares = yf.Ticker(t).fast_info.get("shares")
                break
            except Exception:  # noqa: BLE001
                time.sleep(15 * (attempt + 1))
        if not yf_shares or yf_shares <= 0:
            no_data.append(t)
            continue
        r = simfin_last / yf_shares
        if 0.5 <= r <= 2.0:
            agree.append(t)
        else:
            fixes[t] = 1.0 / r
            print(f"  {t}: simfin {simfin_last:,.0f} vs yf {yf_shares:,.0f} -> x{1 / r:.4g}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1}/{len(suspects)}", flush=True)
        time.sleep(1)

    OUT.write_text(json.dumps({"fixes": fixes, "no_external_data": no_data, "simfin_ok": agree}, indent=1))
    print(
        f"done: {len(fixes)} rescaled, {len(agree)} confirmed OK (income file was wrong), "
        f"{len(no_data)} uncorrectable (delisted, no yf data)",
        flush=True,
    )


if __name__ == "__main__":
    main()
