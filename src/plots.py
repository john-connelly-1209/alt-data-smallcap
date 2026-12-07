"""Session 5 charts, saved to results/. One function per figure.

Each takes already-computed inputs (IC series, SHAP frame, portfolio curves) so
the driver can regenerate the whole set quickly from cached artifacts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAD_C = "#1f77b4"
ALT_C = "#d62728"
BENCH_C = "#7f7f7f"
STRESS = [("2020-01-01", "2020-12-31"), ("2022-01-01", "2022-12-31")]


def _save(fig, out: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    fig.tight_layout()
    path = RESULTS / out
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _stress_bands(ax, label=True):
    for i, (s, e) in enumerate(STRESS):
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="grey", alpha=0.12,
                   label=("stress (2020, 2022)" if (label and i == 0) else "_nostress"))


def universe_comparison(ics: dict, out: str = "universe_comparison.png") -> Path:
    """THE chart: S&P 500 IC vs R2000 traditional / alt / combined IC."""
    labels = ["S&P 500\n(project 3,\ntraditional)", "Russell 2000\ntraditional",
              "Russell 2000\nalt-data only", "Russell 2000\ncombined"]
    vals = [ics["sp500"], ics["r2000_trad"], ics["r2000_alt"], ics["r2000_combined"]]
    colors = [BENCH_C, TRAD_C, ALT_C, "#6a3d9a"]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(labels, vals, color=colors, alpha=0.88)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("mean monthly rank IC")
    ax.set_title("Where the alpha comes from: universe, not alt data\n"
                 "Same traditional factors, two universes; the switch is the whole story")
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, out)


def marginal_ic_attribution(per_source: dict, block_marginal: float,
                            out: str = "marginal_ic_attribution.png") -> Path:
    """Per-source marginal IC (leave-one-out) with error bars from the t-stat."""
    srcs = sorted(per_source, key=lambda s: -per_source[s]["mean"])
    means = [per_source[s]["mean"] for s in srcs]
    # SE recovered from mean/t; guard t≈0
    ses = [abs(per_source[s]["mean"] / per_source[s]["t_stat"])
           if per_source[s]["t_stat"] else np.nan for s in srcs]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(srcs, means, yerr=ses, capsize=5, color=ALT_C, alpha=0.85,
                  error_kw=dict(ecolor="#444", lw=1.3))
    for b, s in zip(bars, srcs):
        ax.text(b.get_x() + b.get_width() / 2, per_source[s]["mean"],
                f"  p={per_source[s]['p_value']:.2f}", ha="center",
                va="bottom", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(block_marginal, color="#333", ls="--", lw=1.2,
               label=f"whole alt block vs trad ({block_marginal:+.4f})")
    ax.set_ylabel("marginal IC (drop-one-source)")
    ax.set_title("What each alt-data source contributes to the combined model\n"
                 "Positive = removing it hurt; error bars ±1 SE, none reaches significance")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, out)


def equity_curves(curves: dict, out: str = "equity_curves.png") -> Path:
    styles = {
        "Combined LightGBM (net)": dict(lw=2.2, color="#6a3d9a"),
        "Traditional LightGBM (net)": dict(lw=1.8, color=TRAD_C),
        "Russell 2000 EW (net)": dict(lw=1.8, color=ALT_C),
        "R2000 EW benchmark (net)": dict(lw=1.8, color=ALT_C),
        "SPY": dict(lw=1.8, color=BENCH_C, ls="--"),
    }
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, c in curves.items():
        if c is None:
            continue
        ax.plot(c.index, c.values, label=name, **styles.get(name, {}))
    ax.set_title("Equity curves, net of 25 bps/side (indexed to 100)")
    ax.set_ylabel("growth of 100")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, out)


def shap_top20(shap_df: pd.DataFrame, alt_features: list[str],
               out: str = "shap_combined_top20.png") -> Path:
    mean_imp = shap_df.mean(axis=1).sort_values(ascending=False).head(20)[::-1]
    colors = [ALT_C if f in set(alt_features) else TRAD_C for f in mean_imp.index]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(mean_imp.index, mean_imp.values, color=colors, alpha=0.88)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRAD_C, alpha=0.88),
               plt.Rectangle((0, 0), 1, 1, color=ALT_C, alpha=0.88)]
    ax.legend(handles, ["traditional", "alt-data"], frameon=False, loc="lower right")
    ax.set_title("Combined LightGBM SHAP importance — top 20 features\n"
                 "(mean |SHAP| over all walk-forward windows)")
    ax.set_xlabel("mean |SHAP value|")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, out)


def ic_time_series(ic_trad: pd.Series, ic_combined: pd.Series,
                   out: str = "ic_time_series.png") -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    _stress_bands(ax)
    for ic, name, color in [(ic_trad, "traditional", TRAD_C),
                            (ic_combined, "combined", "#6a3d9a")]:
        r = ic.sort_index().rolling(12, min_periods=6).mean()
        ax.plot(r.index, r.values, color=color, lw=2, label=f"{name} (12m roll)")
        ax.plot(ic.sort_index().index, ic.sort_index().values, color=color, lw=0.6, alpha=0.3)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_title("Monthly IC: traditional vs combined (12-month rolling mean)")
    ax.set_ylabel("rank IC")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, out)


def feature_stability(shap_df: pd.DataFrame, alt_features: list[str],
                      out: str = "feature_stability.png", n: int = 20) -> Path:
    ranks = shap_df.rank(axis=0, ascending=False)
    top = shap_df.mean(axis=1).sort_values(ascending=False).head(n).index
    mat = ranks.loc[top]
    fig, ax = plt.subplots(figsize=(13, 8))
    im = ax.imshow(mat.values, aspect="auto", cmap="viridis_r", vmin=1, vmax=40)
    ax.set_yticks(range(len(top)))
    alt_set = set(alt_features)
    ax.set_yticklabels([f"{t}  (alt)" if t in alt_set else t for t in top], fontsize=8)
    for i, t in enumerate(top):
        if t in alt_set:
            ax.get_yticklabels()[i].set_color(ALT_C)
    cols = [pd.Timestamp(c) for c in mat.columns]
    tick_idx = [i for i, c in enumerate(cols) if c.month == 1]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([cols[i].year for i in tick_idx])
    ax.set_title("Feature-importance rank across walk-forward windows "
                 "(darker = more important; alt features in red)")
    fig.colorbar(im, ax=ax, label="importance rank (1 = top)")
    return _save(fig, out)


def coverage_by_source(out: str = "coverage_by_source.png") -> Path:
    """Alt-data coverage (% of in-universe stocks with a non-median-filled value) over time."""
    from data_equity import DATA_DIR
    import features_alt as fa

    uni = pd.read_parquet(DATA_DIR / "universe.parquet")
    uni = uni[uni["in_universe"]].copy()
    uni["date"] = pd.to_datetime(uni["date"])
    dates = pd.DatetimeIndex(sorted(uni["date"].unique()))
    in_uni = uni.groupby("date")["ticker"].apply(set)

    reps = {"wikipedia": "wiki_views_30d", "gtrends": "gtrends_4w", "patents": "patents_12m"}
    feats, _ = fa.build_alt_features(dates)
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = {"wikipedia": "#2ca02c", "gtrends": ALT_C, "patents": "#ff7f0e"}
    for src, fname in reps.items():
        wide = feats[fname]
        cov = []
        for d in dates:
            members = in_uni.get(d, set())
            present = wide.loc[d].dropna().index if d in wide.index else []
            cov.append(len(members & set(present)) / len(members) if members else np.nan)
        ax.plot(dates, np.array(cov) * 100, label=src, color=colors[src], lw=2)
    ax.set_title("Alt-data coverage over time (% of in-universe stocks with data)")
    ax.set_ylabel("coverage (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, out)
