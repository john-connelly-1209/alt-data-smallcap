# Alternative Data Alpha in Small-Cap Equities

**A research note. Fourth in a four-project quant arc.**
Out-of-sample window: October 2019 – December 2024 (62 months). All costs 25 bps per side. Core project cost: $0 (free data only).

---

## 1. Executive summary

We tested whether alternative data signals — Wikipedia attention, Google Trends search interest, and USPTO patent activity — improve return prediction in small-cap equities, where analyst coverage is thin and traditional factors are, in principle, less arbitraged. The test was designed to separate two explanations for the null result of the previous project (an ML factor model on the S&P 500 that found an information coefficient of ~0.01): the wrong *universe* (large-caps are too efficiently priced) and the wrong *data* (price and fundamentals are fully arbitraged). Moving to the Russell 2000 addresses the first; adding alternative data addresses the second.

The result is unambiguous on the first question and near-null on the second. The **same traditional factors that produced an IC of 0.010 in the S&P 500 produce an IC of 0.057 in the Russell 2000 — a 5.6× improvement** — with the information ratio (ICIR) rising from 0.08 to roughly 0.50. The universe-efficiency thesis survives cleanly: predictability that was invisible in large-caps is substantial in small-caps. But **alternative data adds essentially nothing on top of those traditional factors**: the marginal IC from all nine alt-data features combined is +0.0021 (t = 0.72, p = 0.48) for the gradient-boosted model and +0.0004 (p = 0.79) for the linear model. Neither is statistically significant, and — importantly — the point estimates themselves sit well below the level the test could plausibly be missing.

The one nuance worth carrying forward: alternative data is *not* worthless in isolation. A model built on the nine alt-data features alone reaches an IC of 0.028, more than the traditional factors managed in the entire S&P 500. Within that block, Google Trends carries almost all of the signal; Wikipedia and patents are close to noise. The alt data simply carries no information the 67 traditional factors have not already priced.

![Universe comparison](universe_comparison.png)

The chart above is the entire thesis in one image. The gap between the grey bar (S&P 500) and the blue bar (Russell 2000, same factors) dwarfs the gap between the blue bar and the purple bar (adding alt data). **The universe is the alpha; the alt data is a rounding error.**

A final, sobering caveat that runs through the whole note: none of this became a deployable edge. The best-IC portfolio nets a Sharpe of 0.48 against an equal-weight Russell 2000 benchmark that nets 0.46, and the passive SPY index beat every configuration over the window. A 5.6× IC improvement bought a rounding error of net performance, because small-cap volatility, 25 bps costs on 60–78% monthly turnover, and delisting losses consume the statistical edge. **Rank skill is real; risk-adjusted profit after costs is not.**

---

## 2. Motivation

This is the capstone of a four-project arc:

1. **Factor Portfolio with Options Hedge Overlay** — long-only factor portfolio with four hedge variants. Finding: hedging is a net drag.
2. **Long/Short Factor Portfolio with Volatility Overlay** — a short leg plus volatility selling as an alternative to options hedging.
3. **ML Alpha Factor Discovery** — machine learning on the S&P 500 with ~80 traditional features. Finding: an IC of 0.01, nonlinearity did not help, and turnover destroyed the returns. The honest negative result that motivates this project.
4. **Alternative Data Alpha in Small-Cap Equities** — this project.

Project 3's central puzzle was that ~80 well-constructed factors, run through a careful walk-forward machine-learning pipeline, extracted almost no predictive signal from the S&P 500. Two hypotheses could explain a near-zero IC. The **efficiency hypothesis** says large-cap prices already reflect everything the factors measure — the market has arbitraged them away. The **data hypothesis** says price and fundamental data are simply insufficient, and any real edge lives in less-structured, less-arbitraged sources.

These are not mutually exclusive, and they suggest different fixes. If the problem is efficiency, move to a less efficient universe. If the problem is data, add data that few participants are systematically exploiting. This project does both at once and, through the three-way model comparison, disentangles their contributions.

The Russell 2000 is the natural less-efficient universe: constituents have a fraction of the analyst coverage of S&P 500 names, information diffuses more slowly, and limits to arbitrage (borrow cost, capacity, liquidity) are more binding. If the efficiency hypothesis is right, traditional factors alone should work better here. The four alternative data sources are the natural less-arbitraged data: retail attention (Wikipedia, Google Trends) and innovation activity (patents) are not in any standard factor model. If the data hypothesis is right, they should add IC on top of the traditional factors.

---

## 3. Universe and data

**Universe construction.** The Russell 2000 is approximated by a screen: at an annual June reconstitution, US-listed common stocks are ranked by market capitalisation and ranks 1001–3000 are taken, with membership held fixed between reconstitutions. Market cap uses SimFin shares outstanding × price. A liquidity filter requires trailing 20-day average dollar volume above $1M at each month-end; names below the threshold drop out and re-enter as liquidity allows. The result is a monthly panel of roughly 1,250–1,900 names, median ~1,700.

**Two deviations from the brief matter for interpretation.** First, the primary price source is SimFin, not yfinance. Yahoo Finance purges all price history for delisted tickers — verified on multiple names — which would impose severe survivorship bias on a small-cap universe with heavy delisting churn. SimFin retains delisted histories, covering ~1,500 delisted names the brief's approach would have silently dropped. Second, because SimFin's daily prices begin in September 2016, the first reconstitution screen is September 2016 rather than June 2016, and the usable panel runs 2016-09 through 2024-12.

**Delisting convention.** Prices simply stop at delisting. We book the delisting month as a −100% return (the conservative choice) rather than carrying the last price forward. This is the honest treatment for a survivorship-safe study, but it is expensive: it costs about 2.9%/year in measured mean return, and it cannot distinguish a bankruptcy from an acquisition (acquisitions typically pay a premium, so absolute returns are understated). Crucially, it applies identically to every model configuration and to the benchmark, so it does not bias the *relative* comparisons that answer the research questions.

**Equity data and fundamentals.** Daily adjusted close and volume come from SimFin for every ticker that ever enters the universe. Fundamentals come from SimFin quarterly income, balance-sheet, and cashflow statements. Fundamental coverage is ~78% of universe tickers — higher than the 60–70% the brief anticipated, because the universe screen itself is built from SimFin's ticker list. SimFin's daily shares-outstanding series required substantial repair (share-class errors, scale switches around splits); 2,819 discontinuities across 1,196 tickers were spliced to continuity, documented in the Session 1 notes.

The four alternative data sources and their coverage:

| Source | Coverage (universe tickers) | Notes |
|---|---|---|
| EDGAR filings | 92% | 92,477 10-K/10-Q filings, MD&A extracted at 95%; scoring deferred (see §11) |
| Google Trends | 55% usable | weekly search interest; density-floored to drop noise-only series |
| Wikipedia pageviews | 47% | daily pageviews; match rate limited by small-cap obscurity |
| USPTO patents | 43% | grant counts; most small-caps hold no patents |

All four are free. Total data cost for the core project: **$0**.

---

## 4. Alternative data sources

**Wikipedia pageviews** (Wikimedia REST API) proxy retail attention. The binding constraint is name-matching: only 49% of universe tickers could be mapped to a Wikipedia article at all, well below the 70–80% the brief hoped for. This is not a bug but a property of the universe — obscure micro-caps frequently have no English Wikipedia article. Unmapped names are correctly left as missing (median-filled at feature time), not fabricated as zero.

**Google Trends** (via pytrends) measures search interest for the company name. It is the bottleneck source: Google aggressively rate-limits, so the pull ran across multiple sessions with exponential backoff. A subtlety emerged in validation that materially affects the honest coverage number. A naive "has any non-zero week" criterion reports 98% coverage — far above the brief's expected 50–60% — but this counts a ticker as covered if even a single week out of 471 is non-zero. Using a **density floor** (non-zero in more than 25% of weeks), the usable coverage is 55%, exactly in the expected range. The floor matters because the spike features are meaningless on a flat series with one isolated blip; sparse series are dropped to missing rather than fed to the model as noise.

**USPTO patents** (PatentsView API) measure innovation activity via grant counts, matched to tickers by assignee organisation. Coverage is 43% — most small-caps simply hold no patents, which is correct, not missing. Patent activity is concentrated in technology, healthcare, and materials.

**A note on Google Trends' index.** The 0–100 index is normalised per query, so a level of 50 for Company A and 50 for Company B do not mean equal search volume. Only within-company changes and spikes carry cross-company meaning, and only after cross-sectional ranking. Our features respect this: they rank the trailing average cross-sectionally rather than treating levels as comparable.

---

## 5. Feature engineering

The feature matrix has **76 features across 163,851 stock-months** (100 months, 3,491 unique tickers): 67 traditional factors plus 9 alternative-data features. The target is the forward one-month return and its cross-sectional rank. Every feature is winsorised at the 1st/99th percentile within each month, converted to a uniform [0,1] cross-sectional rank, and median-filled — never forward-filled across time.

**Traditional features (67).** Ported from project 3's factor library, spanning value, momentum, quality, low-volatility/risk, technical, earnings, and composite categories. The count is 67 rather than project 3's 81 for two reasons. Five features (project-1 factor-score z-scores) had no small-cap equivalent and were dropped. Nine more were dropped for exceeding 50% missingness even within the fundamentals era — three depend on gross profit (which many financial-sector filers omit), five need 8–20 quarters of history that short-lived small-caps lack, and one (analyst earnings surprise) has no data source in SimFin. The missingness rule is measured in two windows (overall and post-2018) to avoid penalising features that are simply empty during the pre-fundamentals ramp-up.

**Alternative features (9).** Three per source:

- *Wikipedia:* `wiki_views_30d` (trailing 30-day mean pageviews, ranked), `wiki_spike` (7-day mean > 2× 30-day mean), `wiki_change` (month-over-month change).
- *Google Trends:* `gtrends_4w` (trailing 4-week average interest, ranked), `gtrends_spike` (latest week > 2× trailing 4-week mean), `gtrends_change` (quarter-over-quarter change).
- *Patents:* `patents_12m` (trailing 12-month grant count, ranked), `patents_delta` (quarter-over-quarter change), `patents_any` (any grant in the trailing quarter).

**Leak safety** received particular attention for the weekly and daily sources. Google Trends is indexed by week *start*; a week containing a month-end runs several days past it, so series are re-indexed by week end and only weeks that closed on or before the month-end are used. Wikipedia zero-filling is bounded to each article's observed span, so an article that did not yet exist is missing rather than a stream of zeros that would make its creation look like an attention explosion. The maximum rank correlation between any feature and the target is 0.064 — no leakage smell.

**Redundancy.** No alternative feature correlates above |r| = 0.7 with any traditional feature. This is a precondition for the alt data adding anything: if it were merely a proxy for an existing factor, it could not contribute. The strongest single link is `wiki_spike` with the Amihud illiquidity measure (r = +0.21) — attention spikes cluster in illiquid names. That the alt data is *not* redundant at the feature level, yet adds nothing at the model level (§7), is the central tension of the results.

---

## 6. Model comparison

Six configurations: three feature blocks (traditional only, alt only, combined) × two models (Ridge, LightGBM). The walk-forward protocol is identical to project 3 — expanding window, minimum 36 training months, one-month purge, inner 3-fold time-series CV — so the ICs are directly comparable across projects. LightGBM re-tunes its 162-point grid annually and refits every step. The first prediction is October 2019; there are 62 out-of-sample months.

| Config | Mean IC | ICIR | L-S spread | (t) | Sharpe (gross) | Sharpe (net) | Turnover |
|---|---|---|---|---|---|---|---|
| trad_ridge | +0.0558 | 0.43 | 1.3% | +0.14 | 0.56 | 0.41 | 59% |
| trad_lgbm | +0.0567 | 0.50 | 27.4% | +2.80 | 0.65 | 0.48 | 77% |
| alt_ridge | +0.0230 | 0.56 | 16.1% | +2.96 | 0.68 | 0.57 | 54% |
| alt_lgbm | +0.0283 | 0.61 | 16.5% | +3.12 | 0.66 | 0.52 | 65% |
| combined_ridge | +0.0562 | 0.44 | 6.7% | +0.70 | 0.69 | 0.55 | 59% |
| **combined_lgbm** | **+0.0588** | 0.50 | 28.1% | +2.72 | 0.64 | 0.48 | 78% |
| R2000 EW benchmark | — | — | — | — | 0.48 | 0.46 | 9% |
| S&P 500 (project 3) | +0.0100 | 0.08 | 3.0% | — | — | 0.62 | 63% |

The table answers three questions.

**Does the universe matter? Decisively.** trad_ridge and trad_lgbm reach IC 0.056–0.057 versus project 3's 0.010 — 5.6×, with ICIR rising from 0.08 to 0.43–0.50. The efficiency thesis is confirmed: the same factors carry far more signal in small-caps. This is the project's headline finding.

**Does nonlinearity matter? Not for IC, but at the tails.** Ridge and LightGBM tie on IC (0.0558 vs 0.0567), reproducing project 3's finding that gradient boosting does not improve rank correlation. But the decile spread separates them sharply — trad_ridge's is indistinguishable from zero (t = 0.14), trad_lgbm's is not (t = 2.80). LightGBM is better at sorting the *extremes*, which is where a concentrated portfolio actually lives, even though its full-cross-section rank skill is no better.

**A necessary caution about the long-short column.** The spread is noise-dominated and must be read with its t-stat. Monthly small-cap returns in this sample reach +1,630%; a single lottery stock in the wrong decile moves a whole month, giving the mean decile return a standard error of 5–10%/year. The trad_ridge (1.3%) versus combined_ridge (6.7%) gap is pure noise despite a 0.0004 IC difference. IC and ICIR — rank-based and robust to these tails — are the metrics that legitimately separate the configurations. Shorting micro-caps is also frequently impractical, so the long-short spread is a diagnostic here, not an implementable strategy.

---

## 7. Marginal IC attribution

The central question of the project: does alternative data add predictive power on top of traditional factors?

**Whole-block marginal IC** (combined minus traditional-only, month by month, paired t-test):

| Model | IC(combined) | IC(traditional) | Marginal IC | t | p |
|---|---|---|---|---|---|
| LightGBM | +0.0588 | +0.0567 | **+0.0021** | +0.72 | 0.475 |
| Ridge | +0.0562 | +0.0558 | **+0.0004** | +0.26 | 0.792 |

**Per-source marginal IC** (drop one source at a time from combined LightGBM):

| Source dropped | Marginal IC | t | p |
|---|---|---|---|
| Google Trends | +0.0034 | +1.15 | 0.253 |
| Patents | +0.0015 | +0.58 | 0.565 |
| Wikipedia | +0.0013 | +0.62 | 0.540 |

![Marginal IC attribution](marginal_ic_attribution.png)

None is statistically significant. The honest reading requires care about statistical power. With ~60 monthly observations against a monthly IC standard deviation near 0.08, the paired test detects a true marginal IC of 0.01 only about one time in six. A null result is therefore weak evidence of absence in general. **But the power caveat does not rescue this result**, because the point estimates themselves (0.0004–0.0034) sit at or below the 0.01 threshold. We are not failing to detect a 0.01 effect; we are estimating an effect that is genuinely near zero. If a marginal IC of 0.003 from Google Trends were real, it would be economically trivial next to the 0.057 the traditional factors already deliver.

The tension with §5 is real and worth naming precisely. The alt features are *not redundant at the feature level* (no correlation above 0.7 with any traditional factor), yet they are *fully redundant at the model level* (they add no IC). The resolution is that "not linearly correlated with any single factor" is a much weaker condition than "carries information the whole factor set has not already priced." The traditional block spans 67 dimensions; the attention and innovation signals, while not proxies for any one of them, evidently live inside the span of the whole set for the purpose of predicting next-month returns.

**Alt data is not worthless in isolation, though.** The alt-only models reach IC 0.023 (Ridge) and 0.028 (LightGBM) from nine features — more than the traditional factors extracted from the entire S&P 500 in project 3. And their ICIR (0.56–0.61) is the *highest* of any configuration: the alt signal is weaker in level but more consistent month to month. Retail attention does predict small-cap returns; it just predicts nothing that price, volume, and fundamentals have not already captured.

---

## 8. Portfolio results

Here the statistical story and the economic story part ways.

![Equity curves](equity_curves.png)

**A 5.6× IC improvement produced essentially no portfolio edge.** The best net Sharpe among the signal models is alt_ridge at 0.57; the best-IC model (combined_lgbm) nets 0.48, barely above the equal-weight Russell 2000 benchmark's 0.46; and trad_ridge (0.41) is *worse* than the benchmark. Passive SPY beat every configuration over the window. Three forces convert a large rank-skill advantage into a null economic result:

1. **Costs.** 25 bps per side on 59–78% monthly turnover is a large drag. Gross-to-net Sharpe decay is 0.15–0.17 across the ML configs, against a benchmark that turns over only 9% monthly and barely decays. This is the same lesson as project 3, amplified: turnover is the enemy, and small-cap costs are higher.
2. **Volatility.** Small-cap return dispersion is far wider than large-cap, so the same rank skill translates into a worse risk-adjusted return. IC measures ordering; Sharpe measures ordering *scaled by volatility*, and the volatility denominator is punishing here.
3. **Delisting drag.** The −100% delisting convention costs ~2.9%/year, applied to every portfolio including the benchmark.

Note that the ranking **inverts** between the two metrics. The highest-IC configurations (combined_lgbm, trad_lgbm) have the *worst* net Sharpe, because their turnover is highest. The low-turnover alt_ridge wins on net Sharpe with less than half the IC. This is a clean illustration of why IC is a research diagnostic, not a portfolio objective.

**Do not compare the net Sharpe directly with project 3's 0.62.** The window differs (62 vs ~83 months), the cost assumption differs (25 vs 10 bps), and the universe volatility differs. The IC comparison is the apples-to-apples one; the Sharpe comparison across projects is not.

### SHAP attribution

![SHAP top 20](shap_combined_top20.png)

On the combined LightGBM model, the alternative-data block carries **8.5% of total mean |SHAP| importance** — in the brief's "present but secondary" band (5–15%). Feature-importance ranks are highly stable across walk-forward windows (rank correlation 0.91), so these are structural, not artifacts of a noisy fit.

The internal breakdown is more informative than the aggregate. `gtrends_change` ranks **8th of 76 features** — the only alt feature the model materially leans on. The two Wikipedia flags and `patents_any` sit at the very bottom (ranks 68, 75, 76); the binaries have little variance and `patents_any` is 0.78-correlated with `patents_12m`. The top of the importance list is dominated by volatility and short-horizon technical features — `idio_vol` is far ahead of everything, at 2.4× the next feature, followed by `price_vs_20ma`, `vol_21d`, and `atr_proxy`. Value and quality barely register. This is a low-volatility-and-reversal model wearing a factor-zoo coat.

The tension with §7 recurs: the model *uses* the alt features (8.5% of importance) but does about as well without them (0.002 marginal IC). SHAP measures how much a fitted model leans on a feature, not whether that feature carries information the others lack. The model happily substitutes `gtrends_change` for correlated traditional signals when splitting, without the substitution improving out-of-sample IC.

---

## 9. Regime and sector analysis

**Regime.** Splitting the out-of-sample window into calm (2019, 2021, 2023–24) and stress (2020, 2022) years:

| Config | Regime | Mean IC | Top-decile Sharpe |
|---|---|---|---|
| combined_lgbm | calm | +0.082 | 0.68 |
| combined_lgbm | stress | +0.022 | 0.60 |
| trad_lgbm | calm | +0.079 | 0.60 |
| trad_lgbm | stress | +0.021 | 0.65 |

Predictability is far higher in calm markets (IC ~0.08) than in stress markets (IC ~0.02) — a nearly 4× degradation. This is intuitive: in the COVID crash and the 2022 drawdown, cross-sectional stock selection was overwhelmed by market-wide moves, and traditional factor ordering broke down.

There is one genuine regime nuance, and it cuts slightly in the alt data's favour. The alt-*only* models hold up markedly better in stress than the traditional models do: the alt-only top-decile Sharpe *rises* from calm to stress (alt_ridge 0.35 → 0.87, alt_lgbm 0.50 → 0.74), while the traditional models' IC collapses. In other words, when the volatility-and-reversal factors that dominate the traditional block stop working, retail-attention signals degrade less. This is the most encouraging single result for the alt-data thesis in the entire study — attention data appears relatively more robust precisely when conventional factors fail.

But it does not survive the marginal test, which is the one that matters for deployment. In *both* regimes the *combined* model tracks the *traditional* model almost exactly (calm 0.082 vs 0.079, stress 0.022 vs 0.021): whatever the alt-only model captures in stress, the traditional factors already capture it too when both are available. The alt data's relative stress robustness is real but redundant. It would matter only in a world where one had *no* traditional factors — which is not the world this project is in.

**Sector.** Per-sector IC for the combined model spans a wide range: healthcare (+0.079), consumer (+0.068), and technology (+0.048) at the top; utilities (+0.004) and communications (−0.006) at the bottom, with financials weak (+0.011). The model's rank skill is concentrated where cross-sectional dispersion and idiosyncratic risk are highest — exactly where the volatility-and-reversal features that dominate the SHAP ranking have the most to work with. Patents did not create a technology/healthcare advantage large enough to separate those sectors from the pack on alt-data grounds; the sector ordering is a traditional-factor phenomenon.

**Turnover decomposition.** The combined and traditional top deciles disagree on 59% of names in an average month. The alternative-data block therefore *moves the portfolio around* considerably — but this churn does not convert to IC. Adding alt data increases turnover (and thus costs) without increasing net Sharpe: it is, on this evidence, adding noise to the selection rather than signal.

---

## 10. Loughran-McDonald bag-of-words baseline (free EDGAR signal)

The EDGAR two-prompt LLM scoring is designed but deferred pending funding (§11). As a zero-cost stand-in, we scored every 10-K/10-Q MD&A section already extracted in Session 2 with the Loughran-McDonald finance-specific sentiment word lists, forming a single tone feature `lm_sentiment = (positive − negative) / (positive + negative)`. This gives one EDGAR-derived feature for free and a lower bound on what the funded LLM scoring would contribute.

We scored **88,130 MD&A sections** (mean tone −0.143 — the Loughran-McDonald lexicon is deliberately negative-heavy, with 893 negative versus 140 positive stems, so a negative average is expected and not a signal of pessimistic filings). The feature was added to the combined model and its marginal IC measured with the same paired-month test as every other source.

| Signal added to combined | Marginal IC | t | p |
|---|---|---|---|
| Loughran-McDonald MD&A tone | **−0.0002** | −0.09 | 0.925 |
| — for comparison, Google Trends | +0.0034 | +1.15 | 0.253 |
| — patents | +0.0015 | +0.58 | 0.565 |
| — Wikipedia | +0.0013 | +0.62 | 0.540 |

The free EDGAR text signal adds **nothing** — a marginal IC of −0.0002, the most precisely-zero result in the entire study (p = 0.93), and the IC of the combined model is unchanged at 0.0588 whether or not it is included. Loughran-McDonald tone is the *weakest* of the four alternative signals, behind even Wikipedia. Filing sentiment, at least in this crude bag-of-words form, is fully priced in this universe.

The interpretation for the deferred LLM scoring is nuanced. Loughran-McDonald tone is a crude approximation of only the *sentiment* dimension the LLM's first prompt scores — it captures none of the guidance, confidence, or (most importantly) accounting-quality dimensions of the two-prompt architecture. That the crude version adds nothing is weak evidence about the LLM sentiment score and says nothing at all about the accounting-quality score, which targets a genuinely different construct (earnings management, accrual conservatism) not present in any of the 76 features. The honest read: this result lowers the priors on the *sentiment* half of the funded stretch goal, while leaving the *accounting-quality* half — the more differentiated signal — untested. That asymmetry is exactly why §12 flags accounting quality, not sentiment, as the one lever worth the $825.

---

## 11. Limitations

- **Screen-based universe approximation.** Our Russell 2000 proxy uses market-cap ranks 1001–3000 with no float adjustment and no IPO/REIT/BDC rules; it will differ from the real index by ~10–15% of constituents.
- **Survivorship and delisting.** SimFin mitigates yfinance's fatal delisted-name purge, but residual bias remains, and the −100% delisting convention (~2.9%/year drag) cannot distinguish bankruptcies from acquisitions.
- **Coverage gaps.** Wikipedia match rate is 47% and Google Trends usable coverage is 55%; the alt-data features are median-filled for roughly half the universe, which mechanically dilutes any signal they carry.
- **Simulated costs.** 25 bps per side may be optimistic for the smallest, least liquid names; true implementation costs (spread, impact, borrow for the short leg) would be worse, and the long-short spread is likely not shortable at all in the deepest micro-caps.
- **Single sample path.** 62 out-of-sample months is one realisation. The marginal-IC t-test has low power at this length; the portfolio Sharpe has wide confidence intervals.
- **The long-short spread is noise-dominated** by extreme small-cap returns and should be read only with its t-statistic.
- **LLM scoring not performed.** The headline EDGAR signal remains a designed-but-unbuilt stretch goal; the Loughran-McDonald baseline is a crude floor, not a substitute.

---

## 12. Conclusion

**Did alternative data produce alpha? No — but the universe did.** The project set out to test two hypotheses and returned a clean verdict on each. Moving from the S&P 500 to the Russell 2000 raised the IC of the very same traditional factors from 0.010 to 0.057, a 5.6× improvement that confirms the efficiency hypothesis: project 3's null result was substantially a universe problem. Adding Wikipedia, Google Trends, and patent features on top of those factors produced a marginal IC of 0.002 (p ≈ 0.5) — a genuine near-null, not merely an underpowered one. The data hypothesis, at least for these three free sources in this universe, is not supported.

**Would we deploy it? No.** The rank-skill improvement did not survive contact with small-cap trading frictions. After 25 bps costs on high turnover, and with wide small-cap volatility in the denominator, the best model netted a Sharpe of 0.48 against a passive equal-weight benchmark's 0.46, and SPY beat them all. The honest summary is that the universe switch produced a large and statistically robust *research* signal and a negligible *economic* one.

**What would we try next?** The single most promising unexplored lever is the deferred EDGAR LLM scoring. The filing text is already downloaded and sectioned; the two-prompt architecture (sentiment plus accounting quality) is fully specified and awaits only ~$825 of Batch API budget. Two features of that plan make it the natural next test rather than more of the same. First, the accounting-quality prompt targets a dimension — earnings management, accrual conservatism — that is genuinely *not* in any of our 76 features and not captured by a bag-of-words tone score, so it is the one signal with a real chance of surviving the redundancy that killed attention and patents. Second, the Loughran-McDonald baseline in §10 gives a free, pre-committed floor against which the LLM's value-add can be measured cleanly. Everything else we tried lives inside the span of traditional factors in this universe; the accounting-quality signal is the one place left to look.

The broader lesson across four projects is consistent and, in its way, reassuring about market efficiency. Public price and fundamental data yield almost nothing in efficiently-priced large-caps; they yield a real ordering in less-efficient small-caps; and freely-available alternative attention data, however intuitively appealing, adds nothing on top because it is already reflected in the price and volume it is supposed to anticipate. The edge, where it exists, is in the universe's inefficiency — not in the data everyone can already see.
