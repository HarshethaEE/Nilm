"""Takes a manually-written day mapping (same schema disaggregate_day()
produces) and runs it through the shared postprocess_day() - the exact same
corrections and flags a live model call gets - so manual reasoning is
validated identically. A missing ac block is filled in as inactive.
Usage: python apply_guardrails.py <scno> <date> <manual.json>
"""
import sys
import json
import pandas as pd

from loader import build_residuals, load_readings, load_equipment
from disaggregate import postprocess_day, build_typical_profile, build_boundary_context
from episodes import load_fridge_kw
from feature_cards import build_card

scno, date_str, manual_file = sys.argv[1], sys.argv[2], sys.argv[3]
with open(manual_file) as f:
    result = json.load(f)

R, good_days, cons, scales = build_residuals()
_, equip = load_equipment()
df = load_readings()
fridge_kw = load_fridge_kw()
n_days = R.shape[0] // 48

date = pd.Timestamp(date_str)
day = df[(df.scno == scno) & (df.ts.dt.normalize() == date)].sort_values("ts")
eq_rows = equip[equip.scno == scno]
day_kw = day.kw.values
typical_kw = build_typical_profile(scales, scno)
sanctioned_kw = float(cons[cons.scno_meter == scno].sanctioned_kw.iloc[0]) if (cons.scno_meter == scno).any() else None
boundary_context = build_boundary_context(df, scno, date)
fc = build_card(scno, R, cons, equip, fridge_kw, n_days)

result = postprocess_day(result, day_kw, eq_rows, typical_kw=typical_kw, sanctioned_kw=sanctioned_kw,
                         ev_history=fc.get("ev_candidate"), boundary_context=boundary_context)

print(f"\n{scno[-6:]}  {date_str}  (manually reasoned, run through the shared postprocess)\n{'='*70}")
for i, s in enumerate(result["slots"]):
    kw = day_kw[i]
    parts = []
    for key in ("induction", "ev"):
        item = s[key]
        if item["active"]:
            t = "" if item["trend"] == "within_day" else f", {item['trend']}"
            parts.append(f"{key} {item['attributed_kw'] * 0.5:.2f}kWh (conf {item['confidence']:.1f}{t})")
    ac = s["ac"]
    if ac["active"]:
        parts.append(f"ac x{ac['units_running']} {ac['attributed_kw'] * 0.5:.2f}kWh (conf {ac['confidence']:.1f})")
    print(f"\n{s['time']}   actual {kw * 0.5:>6.2f} kWh   {', '.join(parts) if parts else 'nothing active'}")
    print(f"    reasoning: {s.get('reasoning', '')}")
    for flag in s.get("flags", []):
        print(f"    ! {flag}")

for w in result.get("day_warnings", []):
    print(f"\nDAY WARNING: {w}")

out_path = manual_file.replace(".json", "_guardrailed.json")
with open(out_path, "w") as f:
    json.dump(result, f, indent=2, default=str)
print(f"\nSaved to {out_path}")
