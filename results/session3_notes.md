# Session 3 notes — Feature engineering

## What was built

- `src/features_alt.py` — 9 alt-data features (3 Wikipedia, 3 Google Trends,
  3 patents) plus an EDGAR block that activates automatically if the funded
  LLM scoring ever produces `edgar_*_scores.parquet`.
- `src/features_trad.py` — traditional factors ported from project 3
  (`ML_Portfolio/src/features.py`), recomputed on the Russell 2000 screen.
- `src/features.py` — skeleton, target, preprocessing, assembly.
- `scripts/validate_session3.py` — all Session 3 checks (all passing).

## Outputs

| file | contents |
|---|---|
| `data/feature_matrix_r2000.parquet` | 163,851 stock-months x 76 features + target (100 months, 3,491 tickers, median 1,704 stocks/month) |
| `data/feature_coverage_r2000.csv` | per-feature raw coverage, overall and in-era |

## Feature count: 76, not the ~89 the brief projected

| | count | why |
|---|---|---|
| project 3 registry | 81 | |
| − project-1 factor scores | −5 | `fs_value/momentum/quality/low_vol` + `composite_z` came from the factor-portfolio repo's S&P 500 z-scores; no small-cap equivalent exists |
| − >50% missing | −9 | see below |
| traditional kept | **67** | |
| + alternative | +9 | 3 Wikipedia, 3 Google Trends, 3 patents |
| **total** | **76** | |

The 9 dropped: `gross_margin`, `gross_profitability`, `gp_growth` (depend on
Gross Profit, which only 80% of filings report — financials routinely omit
it); `earnings_variability`, `sue`, `eps_ttm_growth`, `ni_growth`,
`op_margin_change` (need 8–20 quarters of history that short-lived small-caps
don't have); `earnings_surprise` (all-NaN — SimFin carries no analyst
estimates, same as project 3).

## Key decisions and deviations

1. **The >50%-missing rule is measured in two windows, and applies to
   traditional features only.** SimFin quarterlies start 2016-07-31 and a TTM
   aggregate needs 4 of them, so *nothing* has a TTM value until late 2017 —
   ~15 structurally-empty months that drag the overall missing rate just past
   50% for features that are ~55% covered once data exists. Project 3 handled
   this with a dual overall/in-era test; that was initially lost in the port
   and dropped 21 features instead of 9. In-era is defined as 2018-01-01+.
   Alt features are exempt from the rule entirely: at 43–62% coverage it would
   delete the Wikipedia and patent blocks, which are the object of the study —
   their low coverage is the finding, not a defect.

2. **Market proxy is the equal-weight universe return, not SPY.** This
   project's price matrix holds universe members only. `beta` and `idio_vol`
   are therefore measured against small-caps and are *not* comparable to
   project 3's SPY-based values. Session 4 builds the same equal-weight series
   as its benchmark, so the two are consistent.

3. **Market cap and turnover come from the Session 1 universe panel**, which
   uses the repaired share counts, rather than re-deriving shares from the
   income statement. `turnover_ratio` becomes dollar volume / market cap —
   unit-consistent, and it sidesteps the split-adjustment mismatch between raw
   share counts and the adjusted volume series.

4. **Sector is SimFin `IndustryId // 1000`** (12 sectors), not GICS. Used only
   as a grouping key for the four sector-relative features.

5. **Binary flags are not percentile-ranked.** `wiki_spike`, `gtrends_spike`
   and `patents_any` stay on a 0/1 scale with 0.5 meaning "no data", so three
   states stay distinguishable. Ranking a binary is meaningless and
   median-filling it to 0.5 anyway would assert "no spike" for every uncovered
   stock.

6. **Google Trends is read through `load_gtrends()`**, which applies the 25%
   density floor from Session 2 — 1,937 of 3,424 series. Sparse series are
   dropped to NaN rather than feeding a spike feature that fires on isolated
   blips.

7. **Leak safety on weekly data.** Google Trends is indexed by week *start*; a
   week containing a month-end runs several days past it. The series is
   re-indexed by week end so the as-of sample can only pick up weeks that
   closed on or before the month-end.

8. **Wikipedia zero-filling is bounded to each article's observed span.** The
   API omits zero-view days, so gaps inside a series are real zeros — but
   filling zeros *before* an article existed would make its creation look like
   an enormous attention spike.

## Delisting convention and its cost

Forward return is the target, so Session 1's conservative delisting rule is
applied here: a stock with a price this month and none in any later month is
booked at **−100%**. 387 stock-months (0.24% of the panel, 11.1% of tickers
over 8 years ≈ 1.4%/yr).

**This costs −2.89%/yr in measured mean return** (+9.2%/yr with the
convention, +12.3% without). The rule cannot distinguish a failure from an
acquisition, and acquisitions typically pay a premium — so absolute returns
and Sharpe are understated. It applies identically to every model
configuration, so the Session 4 relative comparisons (the actual research
question) are unaffected. Worth restating in the Session 5 limitations.

## Validation results

- No alt feature correlates |r| > 0.7 with any traditional feature — the alt
  block is not a proxy for existing factors. Strongest single link is
  `wiki_spike` ~ `amihud_illiq` at r = +0.21 (attention spikes cluster in
  illiquid names).
- One within-alt pair above the threshold: `patents_12m` ~ `patents_any`
  at r = +0.78. Expected — both derive from the same grant counts; `patents_any`
  is the binarised version. Kept deliberately: the binary is the one that
  survives for companies with a single grant.
- Max |rank correlation| of any feature with the target is 0.064 (`idio_vol`)
  — no leakage smell.
- Coverage vs the brief's expectations: Wikipedia 48% (vs ~70% — the Session 2
  match rate was only 49%), Google Trends 62% (vs ~50% — above target because
  denser-search names persist longer in the universe, so they occupy more
  stock-months than their 55% ticker share), patents 43% (vs ~60%).

## State for Session 4

`data/feature_matrix_r2000.parquet` is ready. Feature blocks for the
three-way comparison are recoverable from `data/feature_coverage_r2000.csv`
(`block` column: `traditional` = 67, `alt` = 9). Version B (alt-only) will be
thin at 9 features, as the brief anticipated.
