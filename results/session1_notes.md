# Session 1 notes — Universe construction and equity data

## What was built

- `src/data_equity.py` — SimFin-based price/volume/shares data layer with a
  shares-outstanding repair algorithm; fundamentals merge (income + balance +
  cashflow quarterlies).
- `src/universe.py` — Russell 2000 approximation: market-cap ranks 1001–3000
  at annual reconstitution screens, membership held between screens,
  $1M trailing-20d dollar-volume liquidity filter at each month-end.
- `scripts/validate_session1.py` — all Session 1 checks (all passing).
- `scripts/fix_share_scales.py` — one-off arbitration of share-class level
  errors against yfinance current shares outstanding.
- `scripts/retry_missing.py` — yfinance bulk pull with rate-limit-aware
  retry (data retained in `data/price_chunks/` as a cross-check source).

## Outputs

| file | contents |
|---|---|
| `data/universe.parquet` | monthly panel: date, ticker, in_universe, market_cap, avg_dollar_volume (200,000 rows, 3,494 in-universe tickers) |
| `data/june_screens.parquet` | full cap ranking at each reconstitution screen (diagnostics) |
| `data/prices_r2000.parquet` | daily adjusted close, universe tickers (wide) |
| `data/volume_r2000.parquet` | daily volume, universe tickers (wide) |
| `data/fundamentals_r2000.parquet` | SimFin quarterly fundamentals, universe tickers |

## Key decisions and deviations from the brief

1. **Primary price source is SimFin bulk daily share prices, not yfinance.**
   Yahoo purges ALL history for delisted tickers (verified: ATVI, ABMD, AAWW,
   ZNGA all return nothing), which would have imposed severe survivorship
   bias on a small-cap universe with heavy delisting churn — far beyond the
   2–4%/yr the brief anticipated. SimFin retains delisted histories (6,334
   tickers incl. ~1,500+ delisted). yfinance data was still pulled for ~2,700
   live tickers and kept in `data/price_chunks/` as a cross-check.

2. **First reconstitution screen is 2016-09-30, not June 2016.** SimFin
   daily prices begin 2016-09-01. June screens run 2017–2024 as specified.
   Net effect: universe coverage starts Sep 2016 instead of Jun 2016
   (3 months out of 100).

3. **SimFin shares outstanding required repair.** The daily Shares
   Outstanding column has step errors: share-class garbage persisting for
   years (Ford at ~70M shares, AEP at 13.5M — both landed in the "small
   cap" universe before repair), transient 1000x glitches (AYI 2024), and
   scale switches between historical-actual and split-adjusted counts
   (KLAC). Repair: `shares x close / adj_close` must be smooth (price moves
   and splits cancel), so >2.5x one-day steps are data errors; segments are
   spliced to continuity anchored on the most recent observation in the
   full file (through 2026). 2,819 discontinuities across 1,196 tickers
   were spliced. Residual constant-level errors (no discontinuity to
   splice, e.g. MKC counting only voting shares) were arbitrated against
   yfinance current shares outstanding: 22 tickers rescaled, 82 confirmed
   fine (the *income-statement* shares had unit errors instead), 26
   delisted names uncorrectable (documented; see
   `data/shares_scale_fix.json`).

4. **Delisting = -100% return convention.** Prices simply stop at delisting
   in SimFin. Downstream return calculations (Session 4) will treat the
   delisting month as a -100% return (conservative), not carry-forward.

5. **Fundamental coverage is 78%,** above the 60–70% the brief expected,
   because the universe screen itself starts from SimFin's ticker list.

## Known limitations (for the final writeup)

- Screen-based Russell approximation: no float adjustment, no IPO/REIT/BDC
  rules; expect ~10–15% constituent divergence from the real index.
- Early screens (2016–2019) rank a thinner pool (~3,200–3,500 names vs
  ~4,900 later), so ranks 1001–3000 reach deeper into micro-caps; the
  after-filter universe is 1,321 names in 2016 vs 1,800+ from 2021.
- deSPAC mergers with genuine >2.5x overnight dilution are indistinguishable
  from data errors to the splice; pre-merger SPAC-shell caps can be
  inflated (e.g. PHUN Jan-2019 cap is wrong). Affects a handful of
  stock-months among junk names.
- 26 delisted tickers have known-bad share counts with no external arbiter.
- Ticker-reuse risk: SimFin and Yahoo symbols can refer to different
  companies for recycled tickers; relevant to the 22 rescaled names.
- Dollar volume uses SimFin split-adjusted close x split-adjusted volume,
  which preserves dollar volume through splits but is approximate around
  the KLAC-class scale-switch dates.

## State for Session 2

Universe and equity data are complete and validated. Session 2 (alt-data
collection: EDGAR, Wikipedia, Google Trends, patents) can key off
`data/universe.parquet` ticker-months. Note: strip `_delisted`/`_old`
suffixes from SimFin tickers before matching to external sources (SEC CIK
map, Wikipedia article titles, PatentsView assignees).
