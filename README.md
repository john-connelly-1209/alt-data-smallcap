# Alternative Data Alpha in Small-Cap Equities

## Project overview

Combine alternative data signals — Wikipedia attention, Google Trends search interest, and USPTO patent activity — with traditional quantitative factors in a small-cap equity universe where analyst coverage is thin and information travels slowly. Test whether alternative data adds incremental predictive power that traditional factors miss, and whether the same signals work better in less efficient markets.

**EDGAR LLM scoring (two-prompt architecture) is fully designed but deferred until funding is available (~$825 for Batch API). See the "EDGAR stretch goal" section below for the complete specification. The core project runs on free data only.**

This is the fourth project in a quant research arc:
1. **Factor Portfolio with Options Hedge Overlay** — long-only factor portfolio, four hedge variants. Finding: hedging is a net drag. ✅
2. **Long/Short Factor Portfolio with Volatility Overlay** — short leg + vol selling as an alternative to options hedging. ✅
3. **ML Alpha Factor Discovery** — ML on S&P 500 with ~80 traditional features. Finding: IC of 0.01, nonlinearity didn't help, turnover killed returns. The honest negative result that motivates this project. ✅
4. **Alternative Data Alpha in Small-Cap Equities** — this project. Can alt data + less efficient universe produce real alpha?

## The thesis

Project 3 found ~zero alpha in S&P 500 with public data. Two hypotheses explain this: (1) wrong universe — large-caps are too efficiently priced, (2) wrong data — price and fundamentals are fully arbitraged. This project tests both simultaneously by moving to Russell 2000 (less efficient) and adding alternative data (less arbitraged).

## Headline result

**The universe is the alpha; the alt data is a rounding error.** Full analysis in [`results/performance_writeup.md`](results/performance_writeup.md).

The same traditional factors that scored IC 0.010 in the S&P 500 score **IC 0.057 in the Russell 2000 — a 5.6× improvement** (ICIR 0.08 → ~0.50). But adding all nine Wikipedia/Google-Trends/patent features on top adds a **marginal IC of just +0.0021 (p = 0.48)** — a genuine near-null, not merely underpowered. And none of it became a deployable edge: after 25 bps costs on 60–78% turnover, the best model netted Sharpe 0.48 versus an equal-weight benchmark's 0.46, and passive SPY beat every configuration.

| Config | Mean IC | ICIR | Sharpe (net) | Turnover |
|---|---|---|---|---|
| trad_lgbm (Russell 2000) | +0.0567 | 0.50 | 0.48 | 77% |
| alt_lgbm (Russell 2000) | +0.0283 | 0.61 | 0.52 | 65% |
| **combined_lgbm (Russell 2000)** | **+0.0588** | 0.50 | 0.48 | 78% |
| R2000 equal-weight benchmark | — | — | 0.46 | 9% |
| S&P 500 (project 3) | +0.0100 | 0.08 | 0.62* | 63% |

\*Project 3's net Sharpe is not comparable — different window, 10 bps costs, lower-volatility universe. Only the IC comparison is apples-to-apples.

Within the alt block, Google Trends carries nearly all the (small, insignificant) signal; Wikipedia and patents are close to noise. The one unexplored lever is the deferred EDGAR LLM scoring (below), whose accounting-quality prompt targets a dimension genuinely absent from the 76 features.

![Universe comparison](results/universe_comparison.png)

## Key dependencies

```
pip install lightgbm scikit-learn shap pandas numpy scipy statsmodels matplotlib yfinance simfin pytrends requests --break-system-packages
```

Optional (for EDGAR stretch goal): `pip install anthropic --break-system-packages`

## Cost

**$0.** The core project uses only free data sources (Wikipedia, Google Trends, USPTO patents, yfinance, SimFin). The EDGAR LLM scoring stretch goal costs ~$825 if funded later.

## Project structure

```
alt-data-smallcap/
    src/
        universe.py          # Russell 2000 membership, liquidity filter
        data_equity.py       # prices, volume, fundamentals (adapt from prior repos)
        data_edgar.py        # EDGAR download + section extraction (LLM scoring deferred)
        data_wikipedia.py    # Wikipedia pageview API client with caching
        data_gtrends.py      # Google Trends client with rate limiting and checkpointing
        data_patents.py      # USPTO PatentsView API client
        features_trad.py     # traditional features (port from project 3)
        features_alt.py      # alt-data features (attention, patents; EDGAR features added when funded)
        walk_forward.py      # reuse from project 3
        models.py            # reuse from project 3 (Ridge + LightGBM)
        evaluation.py        # IC, SHAP, marginal attribution, universe comparison
        plots.py             # all charts
    data/                    # cached data (parquet, JSON, CSV)
    notebooks/               # EDA, coverage analysis
    scripts/
        pull_all_data.py     # orchestrates all data pulls with progress logging
        run_pipeline.py      # features -> train -> predict -> evaluate (3 versions)
        validate.py          # per-session validation
    results/
    README.md
```

---

## Session prompts for Claude Code

### Session 1 — Universe construction and equity data

**Goal:** Build the Russell 2000 universe with historical membership, liquidity filtering, and all equity data (prices, volume, fundamentals). This is the foundation — no modeling happens until the data layer is solid.

**Context:** This is the Alternative Data Alpha in Small-Cap Equities project (see `AltDataSmallCap_ProjectBrief.pdf`). It reuses the walk-forward CV engine, model wrappers, and evaluation framework from the ml-alpha-discovery repo (project 3). Equity data logic can be adapted from the factor-portfolio data pipeline, but the universe is completely different (Russell 2000 instead of S&P 500).

**What to build:**

1. `src/universe.py` — Russell 2000 membership approximation:

   - **Screen-based approach:** For each June from 2016 through 2024, identify US-listed common stocks ranked 1001–3000 by market capitalization. This approximates the Russell 2000 reconstitution. Between reconstitutions, hold the membership fixed (Russell doesn't add/remove between June dates, except for extreme events).
   - **Market cap source:** Use yfinance to pull shares outstanding × price as of each June 30. Rank all US-listed tickers. Take ranks 1001–3000.
   - **Getting the broad ticker list:** You need a starting list of all US-listed tickers to screen from. Options: (a) pull the full list of tickers from SimFin's bulk data (covers all US-listed), (b) scrape a public source like the NASDAQ screener, or (c) use a static list. SimFin's bulk ticker list is the most reliable free option. Start with all tickers in SimFin's US companies list, supplement with any additional tickers from yfinance if needed.
   - **Liquidity filter:** After identifying membership, require trailing 20-day average dollar volume > $1M at each month-end. Stocks below this threshold are excluded for that month (they re-enter if liquidity improves). This cuts the effective universe to ~1,500–1,800 names per month.
   - **Output:** `data/universe.parquet` — columns: date (monthly), ticker, in_universe (bool), market_cap, avg_dollar_volume.

2. `src/data_equity.py` — prices, volume, fundamentals:

   - **Prices and volume:** Pull daily adjusted close and volume via yfinance for all tickers that appear in the universe at any point (expect ~3,000–4,000 unique tickers over the full period after accounting for turnover). Cache as `data/prices_r2000.parquet` and `data/volume_r2000.parquet`.
   - **Fundamentals:** Pull via SimFin bulk download (same process as projects 1–3). Cache as `data/fundamentals_r2000.parquet`. Expect ~60-70% coverage for small-caps (vs ~80% for S&P 500). This is normal — do not try to fill the gap from other sources; NaN is the correct value.
   - **This is the largest yfinance pull you've done.** ~3,000+ tickers x 9 years of daily data. Budget 3–4 hours with rate limiting. Add progress logging (every 100 tickers) and checkpoint/resume (save partial results so you can restart without re-downloading).

3. `scripts/validate_session1.py`:
   - Print universe size per year (June dates): expect 1,800–2,200 before liquidity filter, 1,400–1,800 after.
   - Print market cap range for the universe: min, median, max. Expect median ~$800M–$1.5B.
   - Print liquidity filter impact: how many stocks removed per year.
   - Print price data coverage: what % of universe stock-months have price data. Expect >95%.
   - Print volume data coverage: what % have volume. Expect >95%.
   - Print fundamental coverage: what % of universe tickers have SimFin data. Expect 60–70%.
   - Print total unique tickers across all years.
   - Print a few sample months: how many stocks in the universe, median market cap, median dollar volume.
   - **Sanity check:** Verify that no S&P 500 stocks appear in the universe (they shouldn't — they're ranks 1–500 by market cap, and you're taking 1001–3000). If any top-500 names appear, the screening logic has a bug.

**Technical notes:**
- The screen-based Russell 2000 approximation is an acknowledged simplification. The actual Russell methodology uses proprietary float-adjusted market cap and has specific rules for IPOs, REITs, and BDCs. Your screen will differ from the actual index by maybe 10–15% of constituents. That's fine — note it in the writeup.
- yfinance may not have data for some delisted small-caps. These stocks will have NaN prices for the months after delisting. Treat this as a -100% return at delisting (conservative) or carry last price forward (optimistic). Document the choice.
- The date range is 2016–2024 (not 2015) because SimFin fundamentals start mid-2016 and the Russell screen needs June 2016 as the first rebalance.
- Save everything as parquet with snappy compression. The price file for 3,000+ tickers will be ~500MB–1GB in memory; parquet compresses this to ~50–100MB.

---

### Session 2 — Alternative data collection

**Goal:** Pull all four alternative data sources: EDGAR filings (download + extract sections for future LLM scoring), Wikipedia pageviews, Google Trends, and USPTO patents. This is the most labor-intensive session — multiple external APIs with different rate limits and data formats.

**Context:** Session 1 built the universe (`data/universe.parquet`) and equity data. This session collects the raw alternative data. EDGAR filings are downloaded and sections extracted now (free), but LLM scoring is deferred until funding is available (~$825). The extracted sections are stored so scoring can be added later without re-downloading.

**What to build:**

1. `src/data_edgar.py` — EDGAR filing download and section extraction:

   - **Filing index:** Use the SEC EDGAR full-text search API or the EDGAR company filings API to get a list of all 10-K and 10-Q filings for each ticker in the universe. You need: CIK number (map from ticker via SEC's company tickers JSON at `https://www.sec.gov/files/company_tickers.json`), filing date, accession number, and filing URL.
   - **Download filings:** Download the full text of each filing. SEC EDGAR requires a User-Agent header with your name and email. Rate limit: 10 requests/second. Cache each filing locally as a text file in `data/edgar_filings/` (organized by CIK/accession).
   - **Section extraction:** Extract the MD&A (Management Discussion and Analysis) and Risk Factors sections from each filing. These are typically identified by heading text in the HTML. Use BeautifulSoup to parse the HTML and regex to find section boundaries. This is fragile — different filers format differently. Aim for ~85–90% extraction success rate.
   - **Output:** `data/edgar_sections.parquet` — columns: ticker, cik, filing_date, filing_type (10-K or 10-Q), accession, mda_text, risk_factors_text, mda_token_count, risk_token_count. NaN for text if extraction failed.
   - **Expected volume:** ~2,000 companies x ~4 filings/year x ~8 years = ~64,000 filings. After filtering (not all file every quarter, some are foreign filers with different forms): expect ~50,000–55,000 actual filings.
   - **Do NOT score filings with the LLM.** LLM scoring is a funded stretch goal (~$825). Just download and extract sections now. The extracted text in `data/edgar_sections.parquet` will be ready for scoring if/when the Batch API budget is approved. See the "EDGAR LLM scoring stretch goal" section at the bottom of this README for the full two-prompt specification.

2. `src/data_wikipedia.py` — Wikipedia pageview data:

   - **API:** Wikimedia REST API: `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/all-agents/{article_title}/daily/{start}/{end}`. No API key needed. Rate limit: 200 req/sec (generous).
   - **Ticker-to-article mapping:** Build a mapping from company name to Wikipedia article title. Start with exact match on company name. For non-matches, try: (a) company name without "Inc", "Corp", "Ltd", etc., (b) the ticker symbol as the article title, (c) fuzzy match with >90% similarity. Store the mapping in `data/wiki_mapping.json`. Expect ~70–80% match rate. Unmapped companies get NaN.
   - **Pull pageviews:** For each mapped company, pull daily pageviews from 2016-01-01 through 2024-12-31. Cache per-company as JSON or parquet in `data/wikipedia/`.
   - **Output:** `data/wiki_pageviews.parquet` — columns: date (daily), ticker, pageviews.
   - **Expected volume:** ~1,500 matched companies x ~3,300 days. ~5M data points. At 200 req/sec, this is fast (~2–3 hours including batching overhead).

3. `src/data_gtrends.py` — Google Trends data:

   - **Library:** pytrends (`from pytrends.request import TrendReq`).
   - **Query strategy:** For each company, search the company name (not ticker — tickers return noise for short/common symbols). Use `geo='US'`, `timeframe` in 6-month windows to get weekly granularity.
   - **Rate limiting:** Google aggressively rate-limits pytrends. Use 5-second delays between requests. On 429 (Too Many Requests), back off exponentially (30s, 60s, 120s). Log all failures.
   - **Checkpoint/resume:** Save progress after each company to `data/gtrends_checkpoint.json` (list of completed tickers). On restart, skip completed tickers. This pull will take 3–4 overnight runs.
   - **Output:** `data/gtrends.parquet` — columns: date (weekly), ticker, search_interest (0–100 index).
   - **Expected coverage:** ~50–60%. Many small-cap names are too obscure for any Google Trends signal (returns all zeros or errors). That's expected — NaN these.
   - **IMPORTANT:** Start this pull on day 1 of the session and let it run overnight. It's the bottleneck. Work on other data sources while it runs.

4. `src/data_patents.py` — USPTO patent data:

   - **API:** PatentsView API v1: `https://api.patentsview.org/patents/query`. Query by `assignee_organization` name. Returns patent grant date, patent number, CPC classification.
   - **Matching:** Company names in patent records are often formatted differently than stock tickers. Use fuzzy matching (>90% threshold) on the assignee organization name vs company name from the universe. Accept ~60–70% match rate.
   - **Output:** `data/patents.parquet` — columns: ticker, grant_date, patent_count (per quarter), patent_class (CPC section).
   - **Expected volume:** Fast pull — the API handles bulk queries. Total time: <1 hour.

5. `scripts/validate_session2.py`:
   - EDGAR: Print total filings downloaded, extraction success rate (% with non-null MD&A, % with non-null Risk Factors), average token count per section, sample 5 extracted MD&A texts (first 200 chars) to verify quality.
   - Wikipedia: Print match rate (% of universe tickers mapped to articles), total pageview data points, sample 3 companies' daily pageview time series (print date range and mean daily views).
   - Google Trends: Print progress (% of tickers completed — this may still be running), coverage rate (% with non-zero data), sample 3 companies' weekly interest time series.
   - Patents: Print match rate (% of tickers with at least 1 patent), distribution of patent counts (median, 75th, 95th percentile per company), sector breakdown of most-patented companies.
   - Overall: Print a coverage summary table by data source × universe.

**Technical notes:**
- SEC EDGAR requires a User-Agent header: `"CompanyName AdminEmail"` (e.g., `"ResearchProject youremail@example.com"`). Without this, requests will be blocked.
- EDGAR filing HTML is notoriously messy. Some filings are in XBRL (structured), others are plain HTML, some are PDF-only (skip these). Test the extraction logic on a diverse sample: 10 large filers (clean HTML), 10 mid-size filers, 10 micro-caps (often messiest).
- Google Trends' 0–100 index is normalized per query, not absolute. A score of 50 for Company A and 50 for Company B do NOT mean the same search volume. Cross-sectional comparison is approximate. The spike indicators (relative to a company's own baseline) are more meaningful than the levels.
- The PatentsView API occasionally returns duplicates or assigns patents to subsidiary names. Dedup by patent number.
- All data should be cached so that re-running the pipeline doesn't re-download. Check for cached file existence before making API calls.

---

### Session 3 — Feature engineering

**Goal:** Build all 9 alternative data features from the free sources (Wikipedia, Google Trends, patents), port the ~80 traditional features to the Russell 2000, and assemble the full feature matrix. EDGAR LLM scoring is deferred — see stretch goal section below.

**Context:** Session 2 collected raw alt data (EDGAR sections downloaded but not scored, Wikipedia pageviews, Google Trends, patent data). This session transforms the free alt data into model-ready features.

**What to build:**

1. `src/features_alt.py` — alternative data features (free sources only):

   **Wikipedia attention (3 features):**
   - `wiki_views_30d`: Trailing 30-day mean daily pageviews, cross-sectionally ranked per month.
   - `wiki_spike`: Binary — 1 if trailing 7-day mean > 2x trailing 30-day mean, else 0.
   - `wiki_change`: Month-over-month % change in trailing 30-day mean pageviews, cross-sectionally ranked.

   **Google Trends (3 features):**
   - `gtrends_4w`: Trailing 4-week average search interest, cross-sectionally ranked per month.
   - `gtrends_spike`: Binary — 1 if latest week > 2x trailing 4-week average, else 0.
   - `gtrends_change`: Quarter-over-quarter change in average search interest, cross-sectionally ranked.

   **USPTO patents (3 features):**
   - `patents_12m`: Trailing 12-month patent grant count, cross-sectionally ranked per month.
   - `patents_delta`: Quarter-over-quarter change in patent count, cross-sectionally ranked.
   - `patents_any`: Binary — 1 if any patent granted in trailing quarter, else 0.

   **Total alternative features: 9.** When EDGAR LLM scoring is funded, 10 more features will be added (5 sentiment + 4 accounting quality + 1 delta), bringing the total to 19. The feature matrix and pipeline are designed to accommodate this — `features_alt.py` should have a clearly marked section for EDGAR features that loads from `data/edgar_sentiment_scores.parquet` and `data/edgar_accounting_scores.parquet` if those files exist, and skips gracefully if they don't.

2. `src/features_trad.py` — port traditional features from project 3:

   - Copy the feature engineering logic from `ml-alpha-discovery/src/features.py`. Adapt to the Russell 2000 universe (different tickers, different date range).
   - **Transaction cost adjustment:** Change the cost assumption in any turnover-related features from 10 bps to 25 bps. This doesn't affect feature values (features don't use costs) but keep the constant consistent for portfolio construction later.
   - **Expected differences from project 3:** Lower fundamental coverage (~60–70% vs ~80%), more missing volume data for illiquid names, wider return distributions (small-caps are more volatile). All handled by the same cross-sectional ranking + median fill.
   - Produce the same ~80 features as project 3.

3. **Assemble the full feature matrix:**
   - Merge traditional features (~80) + alternative features (9) = ~89 features per stock per month.
   - Cross-sectional ranking, winsorizing at 1st/99th percentiles, median fill for missing — same protocol as project 3.
   - Forward 1-month return rank as target variable.
   - Save as `data/feature_matrix_r2000.parquet`.

4. `scripts/validate_session3.py`:
   - Print alt-data feature coverage per feature: what % of stock-months have non-NaN values. Expected: Wikipedia ~70%, Google Trends ~50%, Patents ~60%.
   - Print traditional feature coverage (should match project 3 patterns but with lower fundamental coverage).
   - Print full feature matrix shape: expect ~1,500 stocks x ~96 months x ~89 features.
   - Print feature correlation between alt-data features and traditional features. Flag any pairs with |corr| > 0.7 (redundant).
   - Print all 9 alt-data feature names and their coverage rates in a clean table.
   - Confirm that `features_alt.py` will load EDGAR scores if the parquet files exist (print a message like "EDGAR scores not found — skipping EDGAR features. Run LLM scoring stretch goal to add them.").

**Technical notes:**
- The Google Trends pull from Session 2 may still be running. If it's incomplete, proceed with whatever coverage you have and note the gap. The model can handle NaN features via median fill.
- With only 9 alt-data features (vs 80 traditional), the alt-data-only model (Version B in Session 4) will be thin. That's expected — the free alt data was always supplementary. The more interesting comparison is Version A vs Version C: does adding 9 attention/patent features on top of 80 traditional features improve IC?
- Design `features_alt.py` so that EDGAR features plug in cleanly when available. A simple pattern: check for `data/edgar_sentiment_scores.parquet` and `data/edgar_accounting_scores.parquet` at the top, set a flag, and include/exclude the EDGAR feature block accordingly.

---

### Session 4 — Model training and three-way comparison

**Goal:** Run the walk-forward pipeline for all three model versions (traditional only, alt-data only, combined) with Ridge and LightGBM. Build portfolios and compute the marginal IC attribution.

**Context:** Session 3 produced `data/feature_matrix_r2000.parquet` with ~89 features (80 traditional + 9 alt-data from free sources). When EDGAR scoring is funded, this grows to ~99 features. This session reuses the walk-forward engine and model wrappers from project 3 with minimal adaptation.

**What to build:**

1. **Adapt walk-forward engine:**
   - Copy `walk_forward.py` and `models.py` from the ml-alpha-discovery repo.
   - Adjust: (a) date range starts 2016-01, not 2015-01. (b) Minimum training window is still 36 months, so first prediction is ~February 2019. (c) Feature matrix is `data/feature_matrix_r2000.parquet`.
   - The walk-forward protocol is identical: expanding window, 1-month purge, inner 3-fold CV.

2. **Run six model configurations:**

   | Version | Features | Model | Label |
   |---|---|---|---|
   | A1 | Traditional only (~80) | Ridge | `trad_ridge` |
   | A2 | Traditional only (~80) | LightGBM | `trad_lgbm` |
   | B1 | Alt-data only (9) | Ridge | `alt_ridge` |
   | B2 | Alt-data only (9) | LightGBM | `alt_lgbm` |
   | C1 | Combined (~89) | Ridge | `combined_ridge` |
   | C2 | Combined (~89) | LightGBM | `combined_lgbm` |

   - LightGBM: same grid as project 3 (162 combos), annual re-tuning, 50-round early stopping.
   - Save all predictions: `data/predictions_{label}.parquet` with columns: date, ticker, predicted_rank, realized_rank, realized_return.

3. **Portfolio construction:**
   - For each of the 6 configurations, build an equal-weight top-decile portfolio.
   - Compute daily returns from actual prices.
   - Apply 25 bps each way transaction costs on measured turnover (not 10 bps — this is small-cap).
   - Also build a Russell 2000 equal-weight benchmark (all universe stocks, equal-weight, monthly rebalance).
   - Save equity curves for all.

4. **Marginal IC attribution:**
   - `marginal_ic = IC(combined) - IC(traditional_only)`: the incremental IC from adding alt data.
   - Compute this per-month and report: mean, std, t-statistic, p-value.
   - If p > 0.10, the improvement is not statistically significant — report this clearly.
   - Also compute marginal IC by dropping one alt-data source at a time from the combined model: which source contributes the most?

5. **SHAP analysis:**
   - Run SHAP on the combined LightGBM model (C2).
   - Separate SHAP importances into traditional vs alt-data features.
   - What % of total SHAP importance comes from alt-data features? If < 5%, alt data is negligible. If > 15%, it's meaningful.

6. `scripts/validate_session4.py`:
   - Print the master comparison table:
     ```
     Config          Mean IC   ICIR   L-S Spread   Sharpe(net)   Turnover
     trad_ridge      x.xxx     x.xx   x.x%         x.xx          xx%
     trad_lgbm       x.xxx     x.xx   x.x%         x.xx          xx%
     alt_ridge       x.xxx     x.xx   x.x%         x.xx          xx%
     alt_lgbm        x.xxx     x.xx   x.x%         x.xx          xx%
     combined_ridge  x.xxx     x.xx   x.x%         x.xx          xx%
     combined_lgbm   x.xxx     x.xx   x.x%         x.xx          xx%
     R2000 EW bench  —         —      —            x.xx          ~xx%
     S&P 500 (proj3) 0.010     0.08   3.0%         0.62          63%
     ```
   - Print marginal IC: mean, t-stat, p-value. Flag if p > 0.10.
   - Print SHAP % from alt-data features.
   - Print per-source marginal IC (EDGAR, Wikipedia, Google Trends, Patents).
   - **Key sanity check:** If `trad_ridge` IC in Russell 2000 is NOT higher than project 3's S&P 500 IC (0.01), the universe-efficiency thesis failed. Report this prominently — it's an important finding either way.
   - Save equity curves chart: best combined model, best traditional-only model, Russell 2000 benchmark, SPY.

**Technical notes:**
- Six model runs x ~70 walk-forward steps each. Ridge is fast (<5 min total). LightGBM with annual re-tuning: ~15–20 min per version x 3 = ~45–60 min. Total compute: ~1–1.5 hours.
- The alt-data-only model (Version B) will be thin because 9 features is very few and several have low coverage. That's expected — the point is to test alt-data signal in isolation, not to build a production model from it.
- Transaction costs at 25 bps/side matter more here than in project 3. Gross-to-net Sharpe decay will be larger. Report both.
- The marginal IC t-test has low power with ~70 monthly observations. A marginal IC of 0.01 may not reach p < 0.10 even if real. Note the power limitation.

---

### Session 5 — Evaluation, universe comparison, and writeup

**Goal:** Generate all charts, complete the analysis, write the research note, and finalize the repo.

**Context:** Session 4 produced predictions and portfolios for all 6 configurations. This session synthesizes everything into a research-quality deliverable.

**What to build:**

1. **Charts** — save all to `results/`:

   - `universe_comparison.png`: **The most important chart.** Bar chart with 4 bars: S&P 500 IC (0.01, from project 3), R2000 traditional-only IC, R2000 alt-data-only IC, R2000 combined IC. This tells the entire thesis in one image.
   - `marginal_ic_attribution.png`: Stacked or grouped bar chart showing marginal IC contribution from each alt-data source (EDGAR, Wikipedia, Google Trends, Patents). Shows which sources carry signal and which are noise.
   - `equity_curves.png`: Best combined model, best traditional-only, R2000 benchmark, SPY. Indexed to 100.
   - `shap_combined_top20.png`: SHAP importance for the combined model. Color-code traditional vs alt-data features.
   - `ic_time_series.png`: Monthly IC for traditional-only vs combined, with 12-month rolling average. Highlight 2020 and 2022.
   - `feature_stability.png`: Heatmap of SHAP importance ranks across walk-forward windows for the combined model. Focus on whether alt-data features are stable or noisy.
   - `coverage_by_source.png`: Alt-data coverage rates (% non-NaN) by source over time. Shows whether coverage improves or degrades.

2. **Additional analysis:**

   - **Regime analysis:** Split OOS into calm (2019, 2021, 2023–2024) and stress (2020, 2022). Compute IC and Sharpe separately. Does alt data help more in one regime?
   - **Sector analysis:** Compute IC by GICS sector for the combined model. Do alt-data features help more in tech/biotech (where patents matter) than financials (where they don't)?
   - **Loughran-McDonald bag-of-words baseline (free EDGAR signal):** As a zero-cost alternative to LLM scoring, compute a simple Loughran-McDonald positive/negative word count ratio from the MD&A text already extracted in Session 2 and use it as a feature. This gives you one EDGAR-derived feature for free. Compare its marginal IC vs the other alt-data features. If it adds signal, note in the writeup that the full LLM scoring (when funded) would likely improve on it further.
   - **Turnover decomposition:** What fraction of turnover comes from the alt-data features changing vs the traditional features? If alt data increases turnover without increasing net Sharpe, it's adding noise.
   - **Turnover decomposition:** What fraction of turnover comes from the alt-data features changing vs the traditional features? If alt data increases turnover without increasing net Sharpe, it's adding noise.

3. **Research writeup** — `results/performance_writeup.md`:

   6–8 page research note. Structure:

   **1. Executive summary** (one paragraph + universe comparison chart): "We tested whether alternative data signals improve return prediction in small-cap equities, where analyst coverage is thin and traditional factors are less arbitraged."

   **2. Motivation**: Why the S&P 500 ML project found zero alpha. The efficiency thesis. Why small-caps and alt data are the natural next test.

   **3. Universe and data**: Russell 2000 screen, liquidity filter, four alt-data sources with coverage rates and costs.

   **4. Alternative data sources**: Wikipedia pageviews, Google Trends, USPTO patents — coverage rates, data quality, matching challenges. Note that EDGAR LLM scoring is designed but deferred pending funding (reference the stretch goal section).

   **5. Feature engineering**: 80 traditional + 9 alternative (3 Wikipedia + 3 Google Trends + 3 patents). Coverage analysis. Discuss what EDGAR features would add if funded (10 more features from two-prompt LLM scoring).

   **6. Model comparison**: The 6-configuration table. Does the universe matter? Does alt data matter? Does nonlinearity matter? Three separate questions, one table.

   **7. Marginal IC attribution**: Which alt-data source contributed the most? EDGAR sentiment is expected to be the headline. What added nothing?

   **8. Portfolio results**: Equity curves, Sharpe (gross and net), drawdown, turnover. Comparison with project 3 results.

   **9. Regime and sector analysis**: When and where did alt data help most?

   **10. Limitations**: Screen-based universe approximation. Survivorship bias (2–4%/yr). SimFin coverage gaps. Google Trends coverage at 50–60%. Patent matching at 60–70%. Simulated costs (25 bps may be optimistic for the smallest names). Single sample path (~70 OOS months). LLM scoring consistency.

   **11. Conclusion**: Did alt data produce alpha? Would you deploy this? What would you try next? Be honest — if the answer is "marginal improvement that may not be statistically significant," say that. If it's "EDGAR sentiment is clearly additive, everything else is noise," say that.

4. **Update README.md**: Headline result table (6 configs + benchmarks), universe comparison finding, marginal IC result, repo structure, run instructions, cost summary, limitations.

5. `scripts/validate_session5.py`:
   - Confirm all 7 charts saved to `results/`
   - Confirm `results/performance_writeup.md` exists and is > 4000 words
   - Print headline comparison table
   - Print marginal IC with t-stat and p-value
   - Print SHAP % from alt-data features
   - Print regime analysis summary
   - Print LLM vs Loughran-McDonald comparison
   - Confirm README has been updated

**Technical notes:**
- The writeup should reference projects 1–3 where relevant. This is the capstone of a four-project arc — make the narrative explicit.
- The Loughran-McDonald word list is freely available. The bag-of-words baseline is simple: count positive words minus negative words in the MD&A text (already extracted in Session 2), normalize by total words. This takes 20 minutes to implement and gives you a free EDGAR-derived feature.
- If the Google Trends pull is still incomplete from Session 2, note the coverage gap and report results with and without Google Trends features.
- The writeup should end with a "Next steps" section that flags EDGAR LLM scoring as the funded extension, with the two-prompt architecture already designed and filing text already extracted.
- The honest expected result: with free alt data only (no EDGAR LLM scoring), the universe switch is the main story. Traditional factors in small-caps should produce IC of 0.03-0.06 vs the S&P 500's 0.01. Wikipedia/Google Trends may add 0.005-0.01 marginal IC, patents likely add ~0. The Loughran-McDonald bag-of-words feature (free) may add 0.005-0.01. Total combined IC of 0.03-0.06, driven primarily by the universe, not the alt data. If/when EDGAR LLM scoring is funded, the two-prompt architecture (sentiment + accounting quality) could add 0.02-0.04 marginal IC on top — that's the key unlock the writeup should flag as the natural next step.

---

## EDGAR LLM scoring stretch goal (requires ~$825 funding)

**Status: Fully designed, not built. EDGAR filings are already downloaded and sections extracted (Session 2). This section is ready to execute when Batch API budget is approved.**

The two-prompt architecture below is adapted from prior single-name filing analysis work (step2_llm_signals.py from the INFQ project). The original used synchronous Messages API calls for a small number of filings. This version scales to ~50,000 filings via the Batch API and feeds raw scores as ML features rather than pre-blending with hardcoded weights.

### Prompt 1 — Sentiment analysis

Scores four dimensions on a -10 to +10 scale with explicit word-level anchors:

```
System: You are a financial analyst scoring SEC filing language. Respond ONLY with JSON.

User: You are analyzing a {filing_type} filing for {ticker}. Score the Management Discussion
& Analysis text on four dimensions from -10 to +10.

TEXT TO ANALYZE:
{mda_text[:8000]}

Score each dimension:
1. SENTIMENT (-10 to +10): How optimistic or pessimistic is management about the business?
   Positive indicators: "strong", "exceeded", "growth", "momentum"
   Negative indicators: "challenging", "headwinds", "pressure", "decline"

2. GUIDANCE (-10 to +10): What are they saying about future performance?
   Positive: raised guidance, expanding margins, new opportunities
   Negative: lowered expectations, cautious outlook, uncertainties

3. CONFIDENCE (-10 to +10): How certain/uncertain is management?
   High: specific numbers, concrete plans, bold statements
   Low: "may", "could", "depending on", "uncertain"

4. RISK (-10 to +10): How concerning are the disclosed risks?
   Low risk (+10): routine disclosures, controlled risks, mitigants in place
   High risk (-10): new material risks, uncontrollable factors, legal issues

Return JSON: {"sentiment": N, "guidance": N, "confidence": N, "risk": N}
```

### Prompt 2 — Accounting quality analysis

Scores three dimensions — this is the most differentiated signal in the project:

```
System: You are a financial analyst assessing earnings quality. Respond ONLY with JSON.

User: You are analyzing a {filing_type} filing for {ticker}. Assess accounting quality
from the following text.

TEXT TO ANALYZE:
{mda_text[:8000]}
{risk_factors_text[:8000]}

Assess each dimension:
1. ACCRUALS_QUALITY (0-10): How conservative are their accrual estimates?
   High (8-10): conservative, consistent, well-disclosed
   Low (0-3): aggressive changes, unclear methodologies, large one-time adjustments

2. CASH_CONVERSION (0-10): How well do earnings convert to cash flow?
   High (8-10): OCF > Net Income, improving working capital
   Low (0-3): OCF < Net Income, deteriorating working capital

3. AGGRESSIVE_ACCOUNTING (true/false): Any red flags for earnings management?
   Look for: revenue recognition changes, capitalization policies, channel stuffing

Return JSON: {"accruals_quality": N, "cash_conversion": N, "aggressive": true/false}
```

### Implementation when funded

1. **Pilot first (~$8):** Score 500 filings with both prompts. Verify: (a) JSON parses cleanly, (b) sentiment scores span -10 to +10 (not clustered at 0), (c) accounting scores span 0-10 (not all 5s), (d) actual token counts match estimates. If accounting scores cluster at 5, add anchor examples with concrete filing excerpts.
2. **Full run (~$825):** Submit via Batch API. Use `custom_id` fields encoding filing ID + prompt type (e.g., `"filing_12345_sentiment"`, `"filing_12345_accounting"`). Typical turnaround: 1-4 hours per 10,000 requests.
3. **Output:** `data/edgar_sentiment_scores.parquet` and `data/edgar_accounting_scores.parquet`. When these files exist, `features_alt.py` automatically picks them up and adds 10 EDGAR features to the matrix.
4. **JSON parsing fallback:** Try `json` code-fence extraction first, then raw `{...}` extraction, then defaults (0 for sentiment, 5/5/False for accounting). This pattern from the old script is robust.
5. **Re-run Sessions 4-5** with the expanded feature matrix (~99 features instead of ~89). The key new comparisons: (a) LLM sentiment vs Loughran-McDonald bag-of-words, (b) LLM accruals quality vs ratio-based accruals, (c) Prompt 1 vs Prompt 2 marginal IC attribution.

### Features added (10 total)

**From Prompt 1 (sentiment, 5 features):** `edgar_sentiment`, `edgar_guidance`, `edgar_confidence`, `edgar_risk`, `edgar_sentiment_composite` (mean of 4), `edgar_sentiment_delta` (QoQ change).

**From Prompt 2 (accounting, 4 features):** `edgar_accruals_quality`, `edgar_cash_conversion`, `edgar_aggressive` (binary), `edgar_accounting_delta` (QoQ change in mean quality).

### Cost breakdown

- ~50,000 filings x 2 prompts x ~16k input tokens = ~1.6B input tokens at $0.50/MTok = ~$800
- Output: ~50,000 x 2 x ~200 tokens = 20M tokens at $1.25/MTok = ~$25
- **Total: ~$825**
- Model: `claude-haiku-4-5-20251001`