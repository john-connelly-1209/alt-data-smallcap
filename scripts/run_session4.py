"""Session 4 driver: six model configurations, portfolios, marginal IC, SHAP.

Runs the walk-forward pipeline for the three feature blocks (traditional /
alt-only / combined) x two models (Ridge / LightGBM), then the three
leave-one-alt-source-out LightGBM runs needed for per-source attribution.

Resumable: every config writes ``data/predictions_{label}.parquet`` and is
skipped if that file already exists. A multi-hour run that dies partway can be
restarted with the same command and picks up where it stopped. Pass --force to
recompute everything.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

# LightGBM predicts on numpy while it was fitted on numpy derived from a frame;
# the resulting "no valid feature names" notice is cosmetic (columns are
# positionally aligned) and would otherwise emit ~400 lines per tune.
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

import evaluation as ev  # noqa: E402
import portfolio as pf  # noqa: E402
import walk_forward as wf  # noqa: E402
from models import LightGBMModel, RidgeModel  # noqa: E402

RETUNE_EVERY = 12  # annual re-tuning, as in project 3


def predictions_path(label: str) -> Path:
    return DATA / f"predictions_{label}.parquet"


def run_config(label, features, model_kind, df, months, force=False, collect_shap=False):
    out_path = predictions_path(label)
    shap_path = DATA / f"shap_{label}.parquet"
    if out_path.exists() and not force and (not collect_shap or shap_path.exists()):
        print(f"[{label}] cached — skipping ({len(pd.read_parquet(out_path)):,} rows)", flush=True)
        return pd.read_parquet(out_path)

    print(f"\n[{label}] {len(features)} features, {model_kind}", flush=True)
    t0 = time.time()
    if model_kind == "ridge":
        # a fresh Ridge per step (cheap); the lambda marks it as a factory
        result = wf.run_walk_forward(
            lambda: RidgeModel(), df=df, features=features, months=months, verbose=True
        )
    else:
        # persistent instance so tuned hyperparameters survive between re-tunes
        result = wf.run_walk_forward(
            LightGBMModel(n_jobs=10), df=df, features=features, months=months,
            retune_every=RETUNE_EVERY, collect_shap=collect_shap, verbose=True,
        )
    if collect_shap:
        preds, shap_df = result
        shap_df.to_parquet(shap_path, compression="snappy")
        print(f"[{label}] saved {shap_path.name}", flush=True)
    else:
        preds = result
    preds.to_parquet(out_path, compression="snappy", index=False)
    print(f"[{label}] saved {out_path.name} in {time.time()-t0:.0f}s", flush=True)
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-lospo", action="store_true",
                    help="skip the leave-one-source-out LightGBM runs")
    args = ap.parse_args()

    df, all_features, months = wf.load_matrix()
    blocks = wf.feature_blocks()
    trad, alt = blocks["traditional"], blocks["alt"]
    print(f"matrix {df.shape}  |  {len(trad)} traditional + {len(alt)} alt features")
    summ = wf.window_summary(df, months)
    print(f"walk-forward: {summ['n_steps']} steps, "
          f"{summ['first_prediction'].date()} .. {summ['last_prediction'].date()}, "
          f"avg train rows {summ['avg_train_rows']:,.0f}", flush=True)

    configs = [
        ("trad_ridge", trad, "ridge", False),
        ("trad_lgbm", trad, "lgbm", False),
        ("alt_ridge", alt, "ridge", False),
        ("alt_lgbm", alt, "lgbm", False),
        ("combined_ridge", trad + alt, "ridge", False),
        ("combined_lgbm", trad + alt, "lgbm", True),  # SHAP on the headline model
    ]

    preds: dict[str, pd.DataFrame] = {}
    for label, feats, kind, shap in configs:
        preds[label] = run_config(label, feats, kind, df, months,
                                  force=args.force, collect_shap=shap)

    # --- leave-one-alt-source-out (LightGBM, for per-source attribution) ---
    cov = pd.read_csv(wf.COVERAGE)
    sources = sorted(cov.loc[cov["block"] == "alt", "category"].unique())
    if not args.skip_lospo:
        for src in sources:
            drop = list(cov.loc[(cov["block"] == "alt") & (cov["category"] == src), "feature"])
            label = f"combined_lgbm_no_{src}"
            feats = [f for f in trad + alt if f not in drop]
            preds[label] = run_config(label, feats, "lgbm", df, months, force=args.force)

    # ------------------------------------------------------------ metrics --
    print("\ncomputing portfolios and metrics ...", flush=True)
    prices = pf.load_prices()
    results = {}
    for label in [c[0] for c in configs]:
        p = preds[label]
        ic = ev.compute_ic(p)
        port = pf.build_ml_portfolio(p, prices=prices, top_pct=0.1, cost_bps=pf.COST_BPS)
        ls = ev.compute_long_short_spread(p, top_pct=0.1)
        results[label] = {
            "mean_ic": float(ic.mean()),
            "icir": ev.compute_icir(ic),
            "ls_spread_ann": ls["annualized"],
            "ls_t_stat": ls["t_stat"],
            "sharpe_gross": port["stats_gross"]["sharpe"],
            "sharpe_net": port["stats_net"]["sharpe"],
            "ann_return_net": port["stats_net"]["ann_return"],
            "max_drawdown_net": port["stats_net"]["max_drawdown"],
            "turnover": port["monthly_turnover_mean"],
            "n_months": int(len(ic)),
        }
        port["daily"].to_parquet(DATA / f"portfolio_{label}.parquet", compression="snappy")
        ic.to_frame("ic").to_parquet(DATA / f"ic_{label}.parquet", compression="snappy")
        print(f"  {label:22} IC {results[label]['mean_ic']:+.4f}  "
              f"Sharpe(net) {results[label]['sharpe_net']:+.2f}", flush=True)

    # benchmark: equal-weight R2000 over the OOS window only
    oos_start = str(pd.Timestamp(preds["combined_lgbm"]["date"].min()).date())
    bench = pf.build_r2000_benchmark(prices=prices, start=oos_start)
    bench["daily"].to_parquet(DATA / "portfolio_r2000_ew.parquet", compression="snappy")
    results["r2000_ew_benchmark"] = {
        "sharpe_gross": bench["stats_gross"]["sharpe"],
        "sharpe_net": bench["stats_net"]["sharpe"],
        "ann_return_net": bench["stats_net"]["ann_return"],
        "max_drawdown_net": bench["stats_net"]["max_drawdown"],
        "turnover": bench["monthly_turnover_mean"],
    }

    # --- marginal IC: combined vs traditional-only, per model ---
    marginal = {}
    for model_kind in ["ridge", "lgbm"]:
        m = ev.compute_marginal_ic(preds[f"combined_{model_kind}"], preds[f"trad_{model_kind}"])
        m.pop("series")
        marginal[f"combined_vs_trad_{model_kind}"] = m

    # --- per-source marginal IC: combined minus each source, LightGBM ---
    per_source = {}
    if not args.skip_lospo:
        for src in sources:
            label = f"combined_lgbm_no_{src}"
            if label in preds:
                m = ev.compute_marginal_ic(preds["combined_lgbm"], preds[label])
                m.pop("series")
                per_source[src] = m

    # --- SHAP block share ---
    shap_summary = {}
    shap_path = DATA / "shap_combined_lgbm.parquet"
    if shap_path.exists():
        shap_df = pd.read_parquet(shap_path)
        s = ev.shap_block_share(shap_df, alt)
        shap_summary = {
            "alt_share": s["alt_share"],
            "stability": ev.compute_feature_stability(shap_df),
            "top20": {k: float(v) for k, v in s["per_feature"].head(20).items()},
            "alt_per_feature": {f: float(s["per_feature"].get(f, np.nan)) for f in alt},
        }

    out = {
        "configs": results,
        "marginal_ic": marginal,
        "per_source_marginal_ic": per_source,
        "shap": shap_summary,
        "oos_start": oos_start,
        "cost_bps_per_side": pf.COST_BPS,
    }
    (DATA / "session4_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nsaved session4_results.json")


if __name__ == "__main__":
    main()
