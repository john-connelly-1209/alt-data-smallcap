"""Session 5 validation: charts present, writeup length, headline numbers."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

REQUIRED_CHARTS = [
    "universe_comparison.png", "marginal_ic_attribution.png", "equity_curves.png",
    "shap_combined_top20.png", "ic_time_series.png", "feature_stability.png",
    "coverage_by_source.png",
]


def hr(t):
    print("\n" + "=" * 74 + f"\n{t}\n" + "=" * 74)


ok = True

hr("Charts")
for c in REQUIRED_CHARTS:
    exists = (RESULTS / c).exists()
    ok &= exists
    print(f"  {'OK ' if exists else 'MISSING'} {c}")

hr("Research writeup")
wp = RESULTS / "performance_writeup.md"
if wp.exists():
    words = len(re.findall(r"\S+", wp.read_text(encoding="utf-8")))
    print(f"  performance_writeup.md: {words:,} words "
          f"({'PASS' if words > 4000 else 'FAIL — under 4000'})")
    ok &= words > 4000
else:
    print("  MISSING performance_writeup.md")
    ok = False

s4 = json.loads((DATA / "session4_results.json").read_text())
cfg = s4["configs"]

hr("Headline comparison")
print(f"  R2000 trad_lgbm IC   {cfg['trad_lgbm']['mean_ic']:+.4f}   "
      f"(S&P 500 project 3: +0.0100 -> {cfg['trad_lgbm']['mean_ic']/0.010:.1f}x)")
print(f"  R2000 combined IC    {cfg['combined_lgbm']['mean_ic']:+.4f}")
print(f"  R2000 alt-only IC    {cfg['alt_lgbm']['mean_ic']:+.4f}")

hr("Marginal IC (alt data on top of traditional)")
for k, m in s4["marginal_ic"].items():
    print(f"  {k:28} {m['mean']:+.4f}  t={m['t_stat']:+.2f}  p={m['p_value']:.3f} "
          f"{'(n.s.)' if m['p_value'] > 0.10 else ''}")

hr("SHAP alt-data share")
print(f"  {s4['shap']['alt_share']:.1%} of total importance "
      f"({'negligible' if s4['shap']['alt_share'] < 0.05 else 'meaningful' if s4['shap']['alt_share'] > 0.15 else 'present but secondary'})")

s5_path = DATA / "session5_results.json"
if s5_path.exists():
    s5 = json.loads(s5_path.read_text())

    hr("Regime analysis (calm vs stress)")
    for r in s5["regime"]:
        print(f"  {r['config']:16} {r['regime']:7} IC {r['mean_ic']:+.4f}  "
              f"Sharpe {r['sharpe']:+.2f}  ({r['n_months']} mo)")

    hr("Loughran-McDonald free EDGAR baseline vs LLM (deferred)")
    lm = s5.get("loughran_mcdonald", {})
    if lm.get("available") and "marginal_ic_vs_combined" in lm:
        m = lm["marginal_ic_vs_combined"]
        print(f"  scored {lm['n_filings_scored']:,} filings, mean tone {lm['mean_tone']:+.3f}")
        print(f"  LM marginal IC on top of combined: {m['mean']:+.4f} "
              f"(t={m['t_stat']:+.2f}, p={m['p_value']:.3f})")
        print("  per-source marginal IC for comparison:")
        for k, v in lm.get("per_source_for_comparison", {}).items():
            print(f"    {k:12} {v:+.4f}")
        print("  (LLM two-prompt scoring is designed and deferred; the filing text is")
        print("   already extracted, so this is the free floor the ~$825 run would lift.)")
    else:
        print("  LM baseline not yet computed")
        ok = False

    hr("Sector IC spread (combined LightGBM)")
    sec = sorted(s5["sector_combined"], key=lambda r: -r["mean_ic"])
    print(f"  best:  {sec[0]['sector_name']:18} IC {sec[0]['mean_ic']:+.4f}")
    print(f"  worst: {sec[-1]['sector_name']:18} IC {sec[-1]['mean_ic']:+.4f}")
else:
    print("\nsession5_results.json not found — run scripts/run_session5.py")
    ok = False

hr("README")
readme = ROOT / "AltDataSmallCap_README.md"
if readme.exists():
    txt = readme.read_text(encoding="utf-8")
    updated = "## Results" in txt or "## Headline" in txt or "Headline result" in txt
    print(f"  README results section: {'PRESENT' if updated else 'NOT UPDATED'}")
    ok &= updated

print("\n" + "=" * 74)
print(f"Session 5 validation {'complete — all checks passed.' if ok else 'INCOMPLETE (see above).'}")
