"""Session 4 validation: the six-configuration comparison and attribution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"

# Project 3's S&P 500 result, the comparison this whole project exists to make.
PROJ3 = {"mean_ic": 0.010, "icir": 0.08, "ls_spread_ann": 0.030,
         "sharpe_net": 0.62, "turnover": 0.63}

LABELS = ["trad_ridge", "trad_lgbm", "alt_ridge", "alt_lgbm",
          "combined_ridge", "combined_lgbm"]


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


res = json.loads((DATA / "session4_results.json").read_text())
cfg = res["configs"]

# ------------------------------------------------------- master comparison --
hr("Master comparison  (top-decile portfolio, 25 bps/side, "
   f"{cfg['combined_lgbm']['n_months']} OOS months from {res['oos_start']})")
print(f"{'Config':17} {'Mean IC':>8} {'ICIR':>6} {'L-S Spread':>11} {'(t)':>6} "
      f"{'Sharpe(gr)':>11} {'Sharpe(net)':>12} {'Turnover':>9}")
for lb in LABELS:
    c = cfg[lb]
    print(f"{lb:17} {c['mean_ic']:+8.4f} {c['icir']:6.2f} {c['ls_spread_ann']:10.1%} "
          f"{c['ls_t_stat']:+6.2f} "
          f"{c['sharpe_gross']:11.2f} {c['sharpe_net']:12.2f} {c['turnover']:8.0%}")
b = cfg["r2000_ew_benchmark"]
print(f"{'R2000 EW bench':17} {'—':>8} {'—':>6} {'—':>11} {'—':>6} "
      f"{b['sharpe_gross']:11.2f} {b['sharpe_net']:12.2f} {b['turnover']:8.0%}")
print(f"{'S&P 500 (proj 3)':17} {PROJ3['mean_ic']:+8.4f} {PROJ3['icir']:6.2f} "
      f"{PROJ3['ls_spread_ann']:10.1%} {'—':>6} {'—':>11} {PROJ3['sharpe_net']:12.2f} "
      f"{PROJ3['turnover']:8.0%}")

print("\nREAD THE SPREAD COLUMN WITH ITS t-STAT. Mean decile returns carry a")
print("~5-10%/yr standard error here: monthly small-cap returns reach +1,630%")
print("in this sample, so one lottery stock in the wrong decile moves a whole")
print("month. The spreads are NOT reliably rankable against each other; IC and")
print("ICIR (rank-based) are the metrics that distinguish these configs.")
print("Shorting micro-caps is also often impractical, so the long-short spread")
print("is a diagnostic here, not an implementable strategy.")

# ---------------------------------------------------- the universe question --
hr("KEY CHECK — does the universe switch alone beat project 3?")
tr = cfg["trad_ridge"]["mean_ic"]
print(f"trad_ridge IC in Russell 2000: {tr:+.4f}")
print(f"trad_ridge IC in S&P 500 (project 3): {PROJ3['mean_ic']:+.4f}")
if tr > PROJ3["mean_ic"]:
    print(f"\n  RESULT: {tr / PROJ3['mean_ic']:.1f}x higher. The universe-efficiency")
    print("  thesis SURVIVES: the same traditional factors carry materially more")
    print("  signal in small-caps than in the S&P 500.")
else:
    print("\n  RESULT: NOT higher. The universe-efficiency thesis FAILED — moving to")
    print("  a less efficient universe did not recover predictability. Report this")
    print("  prominently; it is an important negative finding.")

# ------------------------------------------------------------- marginal IC --
hr("Marginal IC — does alt data add anything on top of traditional factors?")
for key, m in res["marginal_ic"].items():
    model = key.rsplit("_", 1)[-1]
    print(f"\n{model.upper()}:  IC(combined) {m['ic_combined']:+.4f}  "
          f"vs IC(traditional) {m['ic_base']:+.4f}")
    print(f"  marginal IC = {m['mean']:+.4f}  (std {m['std']:.4f}, "
          f"n = {m['n_months']} months)")
    print(f"  paired t = {m['t_stat']:+.2f},  p = {m['p_value']:.3f}")
    if m["p_value"] > 0.10:
        print("  >>> NOT statistically significant at p < 0.10.")
    else:
        print("  >>> Significant at p < 0.10.")
print("\nPower note: with ~60 monthly observations this test detects a marginal IC")
print("of ~0.01 only about one time in six. A null result is weak evidence of")
print("absence, not evidence of no effect.")

# --------------------------------------------------------- per-source IC --
hr("Per-source marginal IC (combined LightGBM minus one source at a time)")
ps = res.get("per_source_marginal_ic", {})
if ps:
    print(f"{'source dropped':16} {'marginal IC':>12} {'t':>7} {'p':>7}   reading")
    for src, m in sorted(ps.items(), key=lambda kv: -kv[1]["mean"]):
        verdict = ("carries signal" if m["mean"] > 0.002 and m["p_value"] < 0.10
                   else "no measurable contribution")
        print(f"{src:16} {m['mean']:+12.4f} {m['t_stat']:+7.2f} {m['p_value']:7.3f}   {verdict}")
    print("\nPositive = dropping that source HURT the combined model, i.e. it was")
    print("contributing. Near zero = the model did just as well without it.")
else:
    print("not computed (run without --skip-lospo)")

# -------------------------------------------------------------------- SHAP --
hr("SHAP attribution (combined LightGBM)")
sh = res.get("shap", {})
if sh:
    share = sh["alt_share"]
    print(f"alt-data share of total mean|SHAP| importance: {share:.1%}")
    if share < 0.05:
        print("  >>> below 5% — alt data is negligible to the model")
    elif share > 0.15:
        print("  >>> above 15% — alt data is meaningful to the model")
    else:
        print("  >>> between 5% and 15% — alt data is present but secondary")
    print(f"feature-importance stability across windows: {sh['stability']:.2f} "
          f"({'stable' if sh['stability'] > 0.6 else 'noisy' if sh['stability'] < 0.3 else 'moderate'})")
    print("\nalt features by importance:")
    for f, v in sorted(sh["alt_per_feature"].items(), key=lambda kv: -kv[1]):
        print(f"  {f:22} {v:.5f}")
    print("\ntop 10 features overall:")
    alt_set = set(sh["alt_per_feature"])
    for i, (f, v) in enumerate(list(sh["top20"].items())[:10], 1):
        tag = "ALT " if f in alt_set else "trad"
        print(f"  {i:2}. [{tag}] {f:24} {v:.5f}")
else:
    print("no SHAP output found")

# --------------------------------------------------------------- artifacts --
hr("Artifacts")
for lb in LABELS:
    p = DATA / f"predictions_{lb}.parquet"
    print(f"  {'OK ' if p.exists() else 'MISSING'} {p.name}")
print(f"  {'OK ' if (DATA / 'portfolio_r2000_ew.parquet').exists() else 'MISSING'} "
      "portfolio_r2000_ew.parquet")
print(f"  cost model: {res['cost_bps_per_side']} bps per side")

print("\n" + "=" * 78)
print("Session 4 validation complete.")
