"""Where would the code-side EV budget rule fire, on every household and day,
with NO model call at all (an all-inactive model answer is fed in)?
Shows how conservative the rule is, and which households it cannot help
(a big AC ceiling means a real EV can never exceed the budget).
Usage: python scan_budget.py
"""
import pandas as pd
from loader import build_residuals, load_readings, load_equipment
from disaggregate import postprocess_day, build_boundary_context, build_typical_profile, compute_power_budget

R, good_days, cons, scales = build_residuals()
_, equip = load_equipment(); df = load_readings()
off = lambda: {"active": False, "confidence": 0.1, "attributed_kw": 0, "trend": "insufficient_history"}
print(f"{'consumer':>9} {'max AC+other kW':>16} {'days':>5} {'days auto-marked':>17} {'days w/ data error':>19}  examples (date, slots)")
for scno in sorted(equip.scno.unique()):
    eq = equip[equip.scno == scno]; b = compute_power_budget(eq)
    sanc = float(cons[cons.scno_meter == scno].sanctioned_kw.iloc[0]) if (cons.scno_meter == scno).any() else None
    typ = build_typical_profile(scales, scno); sub = df[df.scno == scno]
    marked, data_err, total = [], 0, 0
    for d in sorted(sub.ts.dt.normalize().unique()):
        day = sub[sub.ts.dt.normalize() == d].sort_values("ts")
        if len(day) != 48:
            continue
        total += 1
        slots = [{"time": str(i), "induction": off(), "ev": off(),
                  "ac": {"active": False, "confidence": 0, "attributed_kw": 0, "units_running": 0},
                  "reasoning": ""} for i in range(48)]
        res = postprocess_day({"slots": slots}, day.kw.values, eq, typical_kw=typ, sanctioned_kw=sanc,
                              boundary_context=build_boundary_context(df, scno, pd.Timestamp(d)))
        n = sum(s["ev"]["active"] for s in res["slots"])
        if n:
            marked.append((str(pd.Timestamp(d).date()), n))
        if any("DATA FLAG" in f for s in res["slots"] for f in s.get("flags", [])):
            data_err += 1
    print(f"{scno[-6:]:>9} {b['max_ac_plus_other_kw']:>16} {total:>5} {len(marked):>17} {data_err:>19}  {marked[:5]}")
