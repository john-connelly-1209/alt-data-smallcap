# Session 4 notes — Model training and three-way comparison

## What was built

- `src/walk_forward.py`, `src/models.py`, `src/evaluation.py`, `src/portfolio.py`
  — ported from project 3 (`ML_Portfolio/src/`). `models.py` is verbatim; the
  others changed only where the data layer differs (see below).
- `src/evaluation.py` gained `compute_marginal_ic()` (paired per-month IC
  difference) and `shap_block_share()`.
- `scripts/run_session4.py` — runs all 9 configurations, resumable.
- `scripts/validate_session4.py` — the comparison table and attribution.

## Outputs

`data/predictions_{label}.parquet` (9), `data/portfolio_{label}.parquet`,
`data/ic_{label}.parquet`, `data/shap_combined_lgbm.parquet`,
`data/session4_results.json`.

## Master comparison — 62 OOS months, 2019-10 .. 2024-12, 25 bps/side

| Config | Mean IC | ICIR | L-S spread | (t) | Sharpe gross | Sharpe net | Turnover |
|---|---|---|---|---|---|---|---|
| trad_ridge | +0.0558 | 0.43 | 1.3% | +0.14 | 0.56 | 0.41 | 59% |
| trad_lgbm | +0.0567 | 0.50 | 27.4% | +2.80 | 0.65 | 0.48 | 77% |
| alt_ridge | +0.0230 | 0.56 | 16.1% | +2.96 | 0.68 | 0.57 | 54% |
| alt_lgbm | +0.0283 | 0.61 | 16.5% | +3.12 | 0.66 | 0.52 | 65% |
| combined_ridge | +0.0562 | 0.44 | 6.7% | +0.70 | 0.69 | 0.55 | 59% |
| combined_lgbm | **+0.0588** | 0.50 | 28.1% | +2.72 | 0.64 | 0.48 | 78% |
| R2000 EW benchmark | — | — | — | — | 0.48 | 0.46 | 9% |
| S&P 500 (project 3) | +0.0100 | 0.08 | 3.0% | — | — | 0.62 | 63% |

## Three questions, three answers

### 1. Does the universe matter? **Yes, decisively.**

The same traditional factors produce **IC 0.056 in the Russell 2000 vs 0.010 in
the S&P 500 — 5.6x** — and ICIR rises from 0.08 to 0.43. This is the project's
headline and it validates the efficiency thesis that motivated the whole arc:
project 3's null result was substantially a *universe* problem, not a
methodology problem.

### 2. Does alternative data matter? **No, not measurably.**

| | marginal IC | t | p |
|---|---|---|---|
| combined vs traditional (LightGBM) | +0.0021 | +0.72 | 0.475 |
| combined vs traditional (Ridge) | +0.0004 | +0.26 | 0.792 |

Per-source, dropping one at a time from combined_lgbm:

| source dropped | marginal IC | t | p |
|---|---|---|---|
| Google Trends | +0.0034 | +1.15 | 0.253 |
| patents | +0.0015 | +0.58 | 0.565 |
| Wikipedia | +0.0013 | +0.62 | 0.540 |

The test is underpowered — ~60 monthly observations detects a true marginal IC
of 0.01 only about one time in six — but that caveat does not rescue the
result: the *point estimates themselves* (0.0004–0.0034) sit well below the
0.01 threshold. This is a genuine near-null, not a detection failure.

**Alt data alone is not worthless, though.** alt_ridge / alt_lgbm reach IC
0.023 / 0.028 from nine features — more than traditional factors managed in the
S&P 500 with eighty. And their ICIR (0.56 / 0.61) is the *highest* of any
config: the alt signal is weaker but more consistent month to month. It simply
carries nothing the 67 traditional factors don't already have.

### 3. Does nonlinearity matter? **Not for IC, but yes at the tails.**

Ridge and LightGBM tie on IC (0.0558 vs 0.0567) — the same finding as project
3. But the decile spread separates them sharply: trad_ridge's is
indistinguishable from zero (t = 0.14) while trad_lgbm's is not (t = 2.80).
Rank correlation across the full cross-section is similar; LightGBM is better
at sorting the *extremes*, which is where a portfolio actually lives.

## The portfolio result contradicts the IC result

**Every ML configuration barely beats — or loses to — equal-weighting the
universe.** Best net Sharpe among the signal models is alt_ridge at 0.57;
combined_lgbm, the best-IC model, nets 0.48 against the benchmark's 0.46.
trad_ridge (0.41) is *worse* than the benchmark.

A 5.6x IC improvement produced no portfolio edge. Three reasons:

1. **Costs.** 25 bps/side on 59–78% monthly turnover. Gross-to-net Sharpe decay
   is 0.15–0.17 across configs, versus a benchmark that turns over 9%.
2. **Volatility.** Small-cap dispersion is far wider, so the same rank skill
   converts into a worse risk-adjusted return.
3. **The delisting convention** costs −2.89%/yr (Session 3), applied to every
   config including the benchmark.

Note the ranking inverts between metrics: the highest-IC configs
(combined_lgbm, trad_lgbm) have the *worst* net Sharpe, because their turnover
is highest. Low-turnover alt_ridge wins on Sharpe with less than half the IC.

**Do not compare net Sharpe directly with project 3's 0.62.** Different window
(62 vs ~83 months), different cost assumption (25 vs 10 bps), different
universe volatility. The IC comparison is the apples-to-apples one; the Sharpe
comparison is not.

## SHAP attribution (combined LightGBM)

- Alt-data block: **8.5%** of total mean|SHAP| — the brief's "present but
  secondary" band.
- Importance stability across windows: **0.91** (very stable; >0.6 is the bar).
- `gtrends_change` ranks **8th of 76 features** — the only alt feature the model
  leans on. `wiki_spike` (75th) and `patents_any` (76th) are dead last; both are
  sparse binaries, and `patents_any` is 0.78-correlated with `patents_12m`.
- Top of the list is volatility and short-horizon technicals — `idio_vol` is
  far ahead of everything (2.4x the next feature), then `price_vs_20ma`,
  `vol_21d`, `atr_proxy`. Value and quality barely register.

The tension worth naming: alt features take 8.5% of SHAP importance but add
0.002 IC. The model *uses* them; it just does about as well without them. SHAP
measures how much a model leans on a feature, not whether that feature carries
information the others lack.

## Deviations from the brief

1. **62 OOS months from 2019-10**, not ~70 from 2019-02. The panel starts
   2016-09 (Session 1's SimFin constraint), and 36 training months + 1 purge
   pushes the first prediction to 2019-10.
2. **The long-short spread column is noise-dominated and must be read with its
   t-stat.** Monthly small-cap returns in this sample reach +1,630%; mean decile
   returns carry a 5–10%/yr standard error, so the spreads are not reliably
   rankable against each other. IC and ICIR are the metrics that separate these
   configs. Shorting micro-caps is also often impractical — the spread is a
   diagnostic, not an implementable strategy.
3. **Benchmark is the equal-weight Russell 2000** built from the Session 1
   universe panel; project 3's four-factor composite came from an S&P 500-only
   repo. SPY is not in this project's price matrix and is cached separately for
   Session 5's chart.
4. **Leave-one-source-out uses LightGBM**, the headline model, at ~37 min per
   run.

## State for Session 5

All predictions, portfolios, IC series and SHAP are cached. Still needed:
`data/spy.parquet` for the equity-curve chart (`portfolio.spy_curve()` returns
None until it exists), plus the regime/sector splits and the
Loughran-McDonald bag-of-words baseline on the Session 2 MD&A text.
