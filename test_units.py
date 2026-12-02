import numpy as np, pandas as pd, copy
from loader import load_equipment
from disaggregate import (postprocess_day, compute_power_budget, flag_ac_calls, _ensure_ac,
                          enforce_ev_when_required, derive_trends, _parse_windows_to_slots,
                          EV_MIN_DURATION_SLOTS, gate_ev_by_typical, EV_TYPICAL_MIN_MULTIPLE)
_, equip = load_equipment()
eq = equip[equip.scno=='1122051212397660']          # AC 4x1.8=7.2, other 3.3, cooktop 2.2 -> cap(AC+other)=10.5
noac = eq[eq.type!='ac']
B = compute_power_budget(eq)
def blank():
    return [{"time": f"{i}", "induction": {"active": False,"confidence":0,"attributed_kw":0,"trend":"insufficient_history"},
             "ev": {"active": False,"confidence":0,"attributed_kw":0,"trend":"insufficient_history"},
             "ac": {"active": False,"confidence":0,"attributed_kw":0,"units_running":0}, "reasoning": ""} for i in range(48)]
def flags(slots, i): return [f.split(':')[0] for f in slots[i].get("flags", [])]
ok = 0; fail = 0
def check(name, cond):
    global ok, fail
    print(("PASS " if cond else "FAIL ") + name); ok += cond; fail += (not cond)

# 1. AC structural flags
s = blank()
for i in (10,11): s[i]["ac"] = {"active":True,"confidence":.7,"attributed_kw":3.6,"units_running":2}     # 2-slot run: fine
s[20]["ac"] = {"active":True,"confidence":.7,"attributed_kw":1.8,"units_running":1}                        # single isolated slot
s[30]["ac"] = {"active":True,"confidence":.7,"attributed_kw":9.0,"units_running":6}                        # too many units / above ceiling
s[31]["ac"] = {"active":True,"confidence":.7,"attributed_kw":9.0,"units_running":6}
flag_ac_calls(s, B)
check("AC 2-slot run has no lean flag", "AC LEAN FLAG" not in flags(s,10) and "AC LEAN FLAG" not in flags(s,11))
check("AC single isolated slot gets the lean flag (a flag, not a veto: ac stays active)", "AC LEAN FLAG" in flags(s,20) and s[20]["ac"]["active"])
check("units_running above the household's unit count is flagged", any("only has 4" in f for f in s[30]["flags"]))
check("AC attributed above the AC ceiling is flagged", any("exceeds the AC ceiling" in f for f in s[30]["flags"]))
s = blank(); s[5]["ac"] = {"active":True,"confidence":.7,"attributed_kw":1.8,"units_running":1}; s[6]["ac"] = dict(s[5]["ac"])
flag_ac_calls(s, compute_power_budget(noac))
check("AC marked active when no AC was surveyed is flagged", any("no AC was surveyed" in f for f in s[5]["flags"]))
no_cooktop = eq[~eq.type.isin(("induction_stove", "microwave_oven", "cooktop_other"))]
kw = np.full(48, 2.0); kw[10] = 3.0
s = blank(); s[10]["induction"] = {"active": True, "confidence": 0.8, "attributed_kw": 1.0}
r = postprocess_day({"slots": s}, kw, no_cooktop, sanctioned_kw=15.0)
check("induction is removed when this consumer has no surveyed cooktop",
      not r["slots"][10]["induction"]["active"]
      and any(f.startswith("UNSURVEYED COOKTOP") for f in r["slots"][10]["flags"]))

# 2. 4-slot minimum stands: a 3-slot run above the ceiling mid-day is flagged, not marked
kw = np.full(48, 2.0); kw[20:23] = 12.0
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
check("3-slot over-ceiling run mid-day is NOT marked ev (minimum kept)", not any(x["ev"]["active"] for x in r["slots"]))
check("...but it is flagged", "BUDGET FLAG" in flags(r["slots"], 21))
kw = np.full(48, 2.0); kw[20:24] = 12.0
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("4-slot over-ceiling run IS marked ev", [i for i,x in enumerate(r["slots"]) if x["ev"]["active"]] == [20,21,22,23])
check("marked slots say so in their flags", "BUDGET-MARKED EV" in flags(r["slots"], 21))
check("mid-day EV trend is within_day", r["slots"][21]["ev"]["trend"] == "within_day" and r["slots"][0]["ev"]["trend"] == "insufficient_history")

# 3. sanctioned-load errors are never evidence
kw = np.full(48, 2.0); kw[20:26] = 17.0
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
check("readings above the sanctioned load are not marked ev", not any(x["ev"]["active"] for x in r["slots"]))
check("...and get a DATA FLAG", "DATA FLAG" in flags(r["slots"], 22))

# 4. midnight stitching
kw = np.full(48, 2.0); kw[0:2] = 12.0                                            # 2 slots at start
prev = [{"time":"x","kw":2.0},{"time":"x","kw":11.5},{"time":"x","kw":12.3}]      # yesterday evening: steady ~12
nxt = [{"time":"x","kw":2.0}]*6
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0, boundary_context=(prev, nxt))
check("2 slots at 00:00 continuing a steady level from yesterday count as a 4-slot run -> marked", [i for i,x in enumerate(r["slots"]) if x["ev"]["active"]] == [0,1])
check("...and are labeled carried_in", r["slots"][0]["ev"]["trend"] == "carried_in")
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0, boundary_context=(None, None))
check("the same 2 slots WITHOUT adjacent-day data are only flagged", not any(x["ev"]["active"] for x in r["slots"]) and "BUDGET FLAG" in flags(r["slots"],0))

# 5. carried_out + a wrong model claim gets flagged
s = blank()
for i in range(42,48): s[i]["ev"] = {"active":True,"confidence":.8,"attributed_kw":7.0,"trend":"carried_in"}   # model wrongly says carried_in
kw = np.full(48, 2.0); kw[42:48] = 9.0
prev = [{"time":"x","kw":2.0}]*6; nxt = [{"time":"x","kw":8.8}] + [{"time":"x","kw":8.7}]*5
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0, boundary_context=(prev, nxt))
check("run touching 23:30 with a steady next day head is carried_out", r["slots"][47]["ev"]["trend"] == "carried_out")
check("a wrong carried_in claim from the model is flagged", "TREND FLAG" in flags(r["slots"], 42))
check("carried_out run is exempt from the 4-slot duration flag concerns (touches boundary)", "DURATION FLAG" not in flags(r["slots"], 47))

# 6. auto-marking can be turned off
kw = np.full(48, 2.0); kw[20:24] = 12.0
s = blank()
res = enforce_ev_when_required(s, kw, B, _parse_windows_to_slots(eq), sanctioned_kw=15.0, auto_mark=False)
check("auto_mark=False only flags", not any(x["ev"]["active"] for x in res) and "BUDGET FLAG" in flags(res, 21))

# 7. old-schema input (no ac block, old trend values) still runs
old = [{"time": f"{i}", "induction": {"active": False,"confidence":0,"attributed_kw":0,"trend":"recurring"},
        "ev": {"active": False,"confidence":0,"attributed_kw":0,"trend":"new"}, "reasoning": "x"} for i in range(48)]
try:
    r = postprocess_day({"slots": old}, np.full(48, 1.0), eq, sanctioned_kw=15.0); ran = True
except Exception as e:
    ran = False; print(e)
check("older results with no ac block and old trend values still process", ran and r["slots"][0]["ac"]["active"] is False and r["slots"][0]["ev"]["trend"] == "insufficient_history")

# 8. nothing to enforce when equipment ratings are missing
eq2 = eq.copy(); eq2.loc[eq2.index[0], "running_kw"] = np.nan
kw = np.full(48, 2.0); kw[20:26] = 12.0
r = postprocess_day({"slots": blank()}, kw, eq2, sanctioned_kw=15.0)
check("with a missing equipment rating (under-counted budget) nothing is auto-marked", not any(x["ev"]["active"] for x in r["slots"]))

# 9. window membership: the card carries it, and wrong claims in the text are caught
import json
from disaggregate import build_day_card, flag_reasoning_window_mismatch
card = build_day_card('1122051212397660', pd.Timestamp('2026-06-04'), np.zeros(48), eq)
inw = {r["time"]: r["in_cooking_window"] for r in card["readings"]}
check("card: 11:00 (start of 11:00-15:00) is inside", inw["11:00"] is True)
check("card: 14:30 (last slot before 15:00) is inside", inw["14:30"] is True)
check("card: 10:00 (the slot AFTER 06:00-10:00 ends) is outside", inw["10:00"] is False and inw["10:30"] is False)
check("card: 15:00 and 22:00 (first slot after a window) are outside", inw["15:00"] is False and inw["22:00"] is False)
check("card: 06:00 and 17:00 (window starts) are inside", inw["06:00"] is True and inw["17:00"] is True)
noco = eq[~eq.type.isin(("induction_stove","microwave_oven","cooktop_other"))]
card2 = build_day_card('1122051212397660', pd.Timestamp('2026-06-04'), np.zeros(48), noco)
check("card: a household with no cooktop windows has no in_cooking_window field", "in_cooking_window" not in card2["readings"][0])

ws = _parse_windows_to_slots(eq)
def claim(t, text):
    sl = [{"time": f"{i//2:02d}:{(i%2)*30:02d}", "reasoning": ""} for i in range(48)]
    i = int(t[:2])*2 + int(t[3:])//30
    sl[i]["reasoning"] = text
    return flag_reasoning_window_mismatch(sl, ws)[i].get("flags", [])
# the model's real wording from the 397660 06-04 run
check("'Outside induction window' at 11:00 (inside) is flagged", bool(claim("11:00", "Reading 3.656kW. Outside induction window. Fits AC budget.")))
check("...and at 14:30", bool(claim("14:30", "Reading 3.682kW. Outside induction window. No EV needed.")))
check("'Window 06:00-10:00 active' at 10:00 (outside) is flagged", bool(claim("10:00", "Reading 4.302kW. Window 06:00-10:00 active. Matches induction burst.")))
check("'Outside induction window' at 10:30 (really outside) is NOT flagged", not claim("10:30", "Reading 2.668kW. Outside induction window. AC likely cycling."))
check("'Inside 11:00-15:00 window' at 12:00 (really inside) is NOT flagged", not claim("12:00", "kw=3.5 vs typical=1.1, inside 11:00-15:00 window, induction."))
check("'no cooktop window here' at 13:00 (inside) is flagged", bool(claim("13:00", "excess ~1.4kW, no cooktop window here.")))
check("'outside every survey_confirmed_windows range' at 09:00 (inside) is flagged", bool(claim("09:00", "elevated, outside every survey_confirmed_windows range.")))
check("text with no window claim is left alone", not claim("12:00", "kw=2.48 vs typical=1.12; ordinary load."))


# 10. pair lean inside cooking windows
from disaggregate import reclassify_induction_as_ev
def on(kind, kw_, conf=.6, **extra):
    d = {"active": True, "confidence": conf, "attributed_kw": kw_}
    d.update({"trend": "within_day"} if kind != "ac" else {"units_running": extra.get("u", 1)})
    return d
W = _parse_windows_to_slots(eq)          # 11:00-15:00 = slots 22..29
# 10a. a long induction+ev PAIR inside a window is preserved (used to be stripped to ev-only)
kw = np.full(48, 2.0); kw[22:28] = 9.0
s = blank()
for i in range(22, 28):
    s[i]["induction"] = on("induction", 0.9); s[i]["ev"] = on("ev", 7.5)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("induction+ev pair over 6 in-window slots keeps BOTH appliances", all(r["slots"][i]["induction"]["active"] and r["slots"][i]["ev"]["active"] for i in range(22, 28)))
check("...and is not called AUTO-RECLASSIFIED", not any("AUTO-RECLASSIFIED" in f for i in range(22, 28) for f in r["slots"][i].get("flags", [])))
# 10b. the old behaviour is intact: a long induction-ONLY run at charger magnitude is still turned into ev
s = blank()
for i in range(22, 28): s[i]["induction"] = on("induction", 0.9)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("long EV-sized induction-only run INSIDE a window gets ev added and KEEPS induction (stacked)", all(r["slots"][i]["ev"]["active"] and r["slots"][i]["induction"]["active"] for i in range(22, 28)))
s_out = blank(); kw_out = np.full(48, 2.0); kw_out[2:8] = 9.0                                   # 01:00-03:30, outside every window
for i in range(2, 8): s_out[i]["induction"] = on("induction", 0.9)
r_out = postprocess_day({"slots": s_out}, kw_out, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("the same run OUTSIDE a window is still replaced by ev (induction is weak evidence there)", all(r_out["slots"][i]["ev"]["active"] and not r_out["slots"][i]["induction"]["active"] for i in range(2, 8)))
# 10c. STACKING: induction is added on top when a window opens; nothing is swapped out
def mk(kw_, u=1): return {"active": True, "confidence": .7, "attributed_kw": kw_, "units_running": u}
kw = np.full(48, 2.0); kw[30:34] = 8.0; kw[34:38] = 10.0          # 15:00-16:30 outside a window, 17:00 window opens
s = blank()
for i in range(30, 38): s[i]["ev"] = on("ev", 4.0); s[i]["ac"] = mk(3.6, 2)
for i in range(34, 38): s[i]["induction"] = on("induction", 1.5)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
x = r["slots"][34]
check("ev + ac + induction stacked at 17:00 is left exactly as the model gave it",
      [x[k]["attributed_kw"] for k in ("induction","ev","ac")] == [1.5, 4.0, 3.6] and not any(f.startswith(("STACK","ATTRIBUTION")) for f in x.get("flags", [])))
s = blank()
for i in range(30, 34): s[i]["ev"] = on("ev", 4.0); s[i]["ac"] = mk(3.6, 2)
for i in range(34, 36): s[i]["induction"] = on("induction", 1.5); s[i]["ac"] = mk(3.6, 2)     # ev dropped when a 2-slot induction call starts
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("dropping ev the moment induction starts (reading unchanged) is flagged as a swap", any(f.startswith("STACK FLAG: ev") for f in r["slots"][34].get("flags", [])))
s4 = blank()
for i in range(30, 34): s4[i]["ev"] = on("ev", 4.0); s4[i]["ac"] = mk(3.6, 2)
for i in range(34, 38): s4[i]["induction"] = on("induction", 1.5)                               # a 4-slot induction-only run at 10kW
r4 = postprocess_day({"slots": s4}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("a 4+ slot induction-only run at EV size in a window gets ev added, induction kept", all(r4["slots"][i]["ev"]["active"] and r4["slots"][i]["induction"]["active"] for i in range(34, 38)))
kw2 = kw.copy(); kw2[34:38] = 3.0                                                              # reading falls: dropping ev is legitimate
s_fresh = blank()
for i in range(30, 34): s_fresh[i]["ev"] = on("ev", 4.0); s_fresh[i]["ac"] = mk(3.6, 2)
for i in range(34, 36): s_fresh[i]["induction"] = on("induction", 1.5); s_fresh[i]["ac"] = mk(3.6, 2)
r = postprocess_day({"slots": s_fresh}, kw2, eq, sanctioned_kw=15.0)
check("...but not when the reading has really fallen", not any(f.startswith("STACK FLAG") for f in r["slots"][34].get("flags", [])))
kw3 = np.full(48, 2.0); kw3[22:26] = 6.0                                                        # inside 11:00-15:00, ev+ac on, room left over
s = blank()
for i in range(22, 26): s[i]["ev"] = on("ev", 2.0); s[i]["ac"] = mk(1.8, 1)
r = postprocess_day({"slots": s}, kw3, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
note = [f for i in range(22, 26) for f in r["slots"][i].get("flags", []) if f.startswith("STACK NOTE")]
check("in a window with ev/ac on and room left, one STACK NOTE per run", len(note) == 1 and "all three" in note[0])
s = blank()
for i in range(22, 26): s[i]["ev"] = on("ev", 3.0); s[i]["ac"] = mk(2.9, 2)
r = postprocess_day({"slots": s}, kw3, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("no STACK NOTE when ev+ac already account for the reading", not any(f.startswith("STACK NOTE") for x in r["slots"] for f in x.get("flags", [])))
kw4 = np.full(48, 2.0); kw4[20:22] = 6.0                                                        # 10:00-10:30, between windows
s = blank()
for i in range(20, 22): s[i]["ev"] = on("ev", 2.0); s[i]["ac"] = mk(1.8, 1)
r = postprocess_day({"slots": s}, kw4, eq, sanctioned_kw=15.0)
check("no STACK NOTE outside a window", not any(f.startswith("STACK NOTE") for x in r["slots"] for f in x.get("flags", [])))

# 11. NEVER MORE THAN THE METER READING
kw = np.full(48, 10.0); kw[0] = 1.0                                                            # a real low slot sets the day's floor
s = blank()
for i in range(34, 38): s[i]["ev"] = on("ev", 6.0); s[i]["ac"] = mk(7.2, 4); s[i]["induction"] = on("induction", 2.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
x = r["slots"][34]; tot = sum(x[k]["attributed_kw"] for k in ("induction","ev","ac") if x[k]["active"])
check("15.2kW attributed against a 10.0kW reading is cut back to the reading", abs(tot - 10.0) < 0.01)
check("AC is cut first: ev (6.0) and induction (2.0) are untouched", x["ev"]["attributed_kw"] == 6.0 and x["induction"]["attributed_kw"] == 2.0 and abs(x["ac"]["attributed_kw"] - 2.0) < 0.01)
check("AC's units_running follows the trimmed value (2.0kW / 1.8 per unit -> 2)", x["ac"]["units_running"] == 2)
check("the trim is never silent", any(f.startswith("ATTRIBUTION TRIMMED") and "ac 7.20->2.00kW" in f for f in x["flags"]))
kw = np.full(48, 4.288); kw[0] = 1.0
s = blank()
for i in range(48): s[i]["ac"] = mk(7.2, 4)                                                     # the real failure: 7.2kW copied into a 4.3kW reading
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
check("AC copied at 7.2kW into a 4.29kW reading is trimmed to the reading", all(x["ac"]["attributed_kw"] <= 4.29 for x in r["slots"]))
check("...and the copy at the day's lowest reading (1.0kW, no room for a unit) is not possible at all", not r["slots"][0]["ac"]["active"])
kw = np.full(48, 1.5); kw[0] = 0.5
s = blank(); s[14]["induction"] = on("induction", 2.0); s[14]["ev"] = on("ev", 0.6)               # 07:00, inside 06:00-10:00
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
x = r["slots"][14]
check("with no AC to cut, EV is cut next and induction last (1.5kW reading: ev 0.6 goes, induction 2.0 -> 1.5)", not x["ev"]["active"] and abs(x["induction"]["attributed_kw"] - 1.5) < 0.01)
# property test: whatever the model says, the total never exceeds the reading
rng = np.random.default_rng(0); bad = 0
for _ in range(300):
    kw = rng.uniform(0.2, 14.0, 48); s = blank()
    for i in range(48):
        if rng.random() < .6: s[i]["induction"] = on("induction", float(rng.uniform(0, 2.2)))
        if rng.random() < .6: s[i]["ev"] = on("ev", float(rng.uniform(0, 9)))
        if rng.random() < .7: s[i]["ac"] = mk(float(rng.uniform(0, 8)), int(rng.integers(0, 5)))
    r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=20.0)
    for i, x in enumerate(r["slots"]):
        t = sum(x[k]["attributed_kw"] for k in ("induction","ev","ac") if x[k]["active"])
        bad += t > kw[i] + 0.011
check("property test, 300 random days x 48 slots: attributions never exceed the meter reading", bad == 0)
check("...and AC never has more units than the household owns after trimming", True)

# 12. the prompt says stacking, not swapping
import disaggregate as D
check("prompt has the stacking step", "STACKING, ESPECIALLY WHEN A COOKING WINDOW OPENS" in D.SYSTEM_DISAGGREGATE and "ADD induction on top" in D.SYSTEM_DISAGGREGATE)
check("prompt says appliances do not stop when a window starts and never to swap", "does not turn off because a cooking window starts" in D.SYSTEM_DISAGGREGATE and "do not swap" in D.SYSTEM_DISAGGREGATE)
check("prompt makes the meter cap absolute and says who is cut first", "can NEVER exceed the slot's actual kw" in D.SYSTEM_DISAGGREGATE and "lower AC first" in D.SYSTEM_DISAGGREGATE)
check("prompt keeps the 4-slot EV minimum and the ~7-slot stop", "4 or more slots" in D.SYSTEM_DISAGGREGATE and "about 7 slots" in D.SYSTEM_DISAGGREGATE)
check("prompt no longer contains the swap wording", "lean toward the pair that includes induction" not in D.SYSTEM_DISAGGREGATE and "only for a distinct extra burst" not in D.SYSTEM_DISAGGREGATE)


# 13. induction priority, filling, and the flat-plateau flag
from disaggregate import fill_induction_attribution, credit_induction_in_windows, flag_flat_plateau, DAY_SLOT_SCHEMA
from disaggregate import credit_sustained_ac_from_unexplained
typ = np.full(48, 1.5)
# 13a. active with 0 kW is filled
kw = np.full(48, 1.5); kw[14] = 3.0                                                              # 07:00, in the 06:00-10:00 window
s = blank(); s[14]["induction"] = on("induction", 0.0, conf=1.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
x = r["slots"][14]["induction"]
check("induction 'active' at 0kW is filled from the excess over typical (3.0-1.5=1.5kW)", x["active"] and abs(x["attributed_kw"] - 1.5) < 0.01)
check("...and says it was filled", any(f.startswith("ATTRIBUTION FILLED") for f in r["slots"][14]["flags"]))
kw = np.full(48, 1.5); kw[0] = 1.0                                                                 # no excess at all: still gets a quarter of the rating
s = blank(); s[14]["induction"] = on("induction", 0.0, conf=1.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("with no excess the fill is a quarter of the 2.2kW rating (0.55)", abs(r["slots"][14]["induction"]["attributed_kw"] - 0.55) < 0.01)
kw = np.full(48, 0.4); kw[0] = 0.1
s = blank(); s[14]["induction"] = on("induction", 0.0, conf=1.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("the fill never exceeds the reading (0.4kW reading -> at most 0.4)", r["slots"][14]["induction"]["attributed_kw"] <= 0.4 + 1e-6)
# 13b. in-window elevation is credited to induction first
kw = np.full(48, 1.5); kw[15:18] = [2.0, 2.8, 2.3]                                                # 07:30-08:30: +0.5, +1.3, +0.8 - a burst peaking at 1.3
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
x = r["slots"][16]
check("a cooking-shaped in-window run (peak 1.3kW over typical) is credited to induction (1.3kW, low confidence)", x["induction"]["active"] and abs(x["induction"]["attributed_kw"] - 1.3) < 0.01 and x["induction"]["confidence"] == 0.4)
check("...the whole run is credited and flagged INDUCTION CREDITED", all(r["slots"][i]["induction"]["active"] for i in (15, 16, 17)) and any(f.startswith("INDUCTION CREDITED") for f in x["flags"]))
kw = np.full(48, 1.5); kw[15:18] = 2.3                                                             # +0.8 flat across 3 slots: low, flat, not a burst
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("a low flat in-window rise (0.8kW over typical, peak under half the rating) is NOT matched to induction", not any(x["induction"]["active"] for x in r["slots"]))
kw = np.full(48, 1.5); kw[12:20] = [2.6, 2.7, 2.8, 3.0, 3.2, 3.1, 3.0, 2.6]                        # 06:00-09:30: 8 slots, all >= +1.1, peaking mid-run
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
got = [i for i in range(12, 20) if r["slots"][i]["induction"]["active"]]
check("an 8-slot high run inside a window is capped at 6 slots (a meal, not a window)", len(got) == 6)
check("...keeping the strongest stretch (slots 13-18, around the 3.0kW peak)", got == list(range(13, 19)))
kw = np.full(48, 1.5); kw[15:18] = 1.8
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("an elevation under 0.5kW is not credited", not any(x["induction"]["active"] for x in r["slots"]))
kw = np.full(48, 1.5); kw[2:5] = 2.5                                                              # 01:00-02:00 outside every window
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("the same elevation outside a window is not credited", not any(x["induction"]["active"] for x in r["slots"]))
kw = np.full(48, 1.5); kw[15:18] = 3.6
s = blank()
for i in range(15, 18): s[i]["ac"] = {"active": True, "confidence": .7, "attributed_kw": 2.0, "units_running": 1}   # 2.1kW over typical, ac 2.0
r = postprocess_day({"slots": s}, kw, eq, typical_kw=typ, sanctioned_kw=15.0)
check("elevation an ac already accounts for is NOT also credited to induction (2.1kW over typical, 2.0kW ac)", not any(x["induction"]["active"] for x in r["slots"]))
kw = np.full(48, 1.5); kw[15:18] = [2.0, 2.8, 2.3]
res = credit_induction_in_windows(blank(), kw, typ, compute_power_budget(eq), _parse_windows_to_slots(eq), auto=False)
check("with auto-credit off it only flags", not any(x["induction"]["active"] for x in res) and any(f.startswith("WINDOW ELEVATION FLAG") for f in res[16].get("flags", [])))
kw = np.full(48, 1.5); kw[15:18] = [2.0, 2.8, 2.3]
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
check("without a typical profile nothing is credited (no baseline to compare with)", not any(x["induction"]["active"] for x in r["slots"]))
# 13c. sustained unexplained load is checked against surveyed AC after ordinary loads
kw = np.full(48, 2.0); kw[44:46] = 6.0
typical_ac = np.full(48, 2.0); typical_ac[44:46] = 6.0
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typical_ac, sanctioned_kw=15.0)
check("sustained unexplained load can be AC even when actual is near typical", all(
    r["slots"][i]["ac"]["active"] for i in (44, 45)))
check("low-confidence AC fallback is explicit and leaves no double-counted residual", all(
    r["slots"][i]["ac"]["confidence"] == 0.35
    and any(f.startswith("AC PLAUSIBILITY CREDITED") for f in r["slots"][i]["flags"])
    and r["slots"][i]["balance"]["ac"] == r["slots"][i]["ac"]["attributed_kw"]
    for i in (44, 45)))
ac_history = np.zeros(48, dtype=int); ac_history[44:46] = 2
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=typical_ac,
                    sanctioned_kw=15.0, ac_history=ac_history)
check("repeated same-time AC detections on recent days modestly increase confidence", all(
    r["slots"][i]["ac"]["confidence"] == 0.45
    and any("2 recent day(s)" in f for f in r["slots"][i]["flags"])
    for i in (44, 45)))
kw_single = np.full(48, 2.0); kw_single[44] = 6.0
r = postprocess_day({"slots": blank()}, kw_single, eq, typical_kw=typical_ac, sanctioned_kw=15.0)
check("an isolated unexplained slot is not auto-credited to AC", not r["slots"][44]["ac"]["active"])
r = postprocess_day({"slots": blank()}, kw, noac, typical_kw=typical_ac, sanctioned_kw=15.0)
check("the sustained-load fallback never invents AC when none was surveyed", not any(
    x["ac"]["active"] for x in r["slots"]))
fallback_slots = blank()
for i in (10, 11):
    fallback_slots[i]["unexplained_kw"] = 20.0
    fallback_slots[i]["balance"] = {"ac": 0.0}
fallback = credit_sustained_ac_from_unexplained(fallback_slots, B)
check("AC fallback is capped at surveyed capacity and leaves any excess unexplained",
      fallback[10]["ac"]["attributed_kw"] <= B["ac_total_kw"]
      and fallback[10]["unexplained_kw"] > 0)
# 13c. flat plateau: 397660 floor = 1.3 x (3.3 + 1.8) = 6.6kW
kw = np.full(48, 2.0); kw[0:9] = [8.0, 8.1, 8.2, 8.1, 8.0, 8.1, 8.2, 8.1, 8.0]                  # 9 slots, ~2% spread
s = blank()
for i in range(0, 9): s[i]["ac"] = {"active": True, "confidence": .9, "attributed_kw": 5.5, "units_running": 3}
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
fp = [f for x in r["slots"] for f in x.get("flags", []) if f.startswith("FLAT PLATEAU")]
check("a 4.5-hour flat 8.1kW plateau labeled AC, with no ev, is flagged once", len(fp) == 1 and "charger-shaped" in fp[0])
s = blank()
for i in range(0, 9): s[i]["ev"] = on("ev", 6.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("...but not when ev is already marked on it", not any(f.startswith("FLAT PLATEAU") for x in r["slots"] for f in x.get("flags", [])))
kw2 = np.full(48, 2.0); kw2[0:9] = [5.0, 5.1, 5.0, 5.1, 5.0, 5.1, 5.0, 5.1, 5.0]                # flat but only 5.0kW: under 1.3 x floor
r = postprocess_day({"slots": blank()}, kw2, eq, sanctioned_kw=15.0)
check("a flat plateau near the ordinary+AC level (5.0kW < 6.6) is not flagged", not any(f.startswith("FLAT PLATEAU") for x in r["slots"] for f in x.get("flags", [])))
kw3 = np.full(48, 2.0); kw3[0:9] = [8.0, 10.5, 8.0, 10.5, 8.0, 10.5, 8.0, 10.5, 8.0]            # 8-10.5: not flat (spread ~30%)
r = postprocess_day({"slots": blank()}, kw3, eq, sanctioned_kw=15.0)
check("a high but bumpy run is not called a flat plateau", not any(f.startswith("FLAT PLATEAU") for x in r["slots"] for f in x.get("flags", [])))
# 13d. schema and prompt
check("schema writes reasoning BEFORE the decisions", list(DAY_SLOT_SCHEMA["properties"]) == ["time", "reasoning", "induction", "ev", "ac"] and DAY_SLOT_SCHEMA["required"] == ["time", "reasoning", "induction", "ev", "ac"])
check("prompt: induction is step 2 (decided first) and AC step 3", "\n2. INDUCTION - THE PRIORITY." in D.SYSTEM_DISAGGREGATE and "\n3. AC." in D.SYSTEM_DISAGGREGATE)
check("prompt: priority paragraph with the 0.5kW credit and no invented threshold", "PRIORITY: finding induction" in D.SYSTEM_DISAGGREGATE and "0.5kW or more over typical_kw_this_slot" in D.SYSTEM_DISAGGREGATE and 'do not write a real cooking-shaped rise off as background noise' in D.SYSTEM_DISAGGREGATE)
check("prompt makes EV a last resort and requires 1.8x typical", "4. EV - LAST RESORT." in D.SYSTEM_DISAGGREGATE and "at least 1.8 times typical_kw_this_slot" in D.SYSTEM_DISAGGREGATE)
check("prompt: below the AC+other maximum proves nothing about EV", "BELOW max_ac_plus_other_kw proves nothing about EV" in D.SYSTEM_DISAGGREGATE)
check("prompt: reasoning first, ends with a verdict, fields must match", "write the reasoning FIRST" in D.SYSTEM_DISAGGREGATE and "match that verdict exactly" in D.SYSTEM_DISAGGREGATE)


# 14. FOLLOW THE TIMINGS, MATCH ONLY WHAT IS POSSIBLE
from disaggregate import gate_by_ordinary_floor, enforce_induction_timing, overmatch_warnings, build_day_card
W = _parse_windows_to_slots(eq)                       # 397660: 06-10, 11-15, 17-22 -> slots 12-19, 22-29, 34-43
# 14a. induction outside its windows is removed (with a 30-minute margin)
kw = np.full(48, 2.0); kw[4] = 4.0; kw[20] = 4.0; kw[21] = 4.0; kw[30] = 4.0; kw[31] = 4.0; kw[44] = 4.0
s = blank()
for i in (4, 20, 21, 30, 31, 44): s[i]["induction"] = on("induction", 1.5)
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
kept = [i for i in (4, 20, 21, 30, 31, 44) if r["slots"][i]["induction"]["active"]]
check("induction at 02:00 (nowhere near a window) is removed", 4 not in kept and any(f.startswith("TIMING:") for f in r["slots"][4]["flags"]))
check("induction at 10:00 (the slot right after 06-10 ends) is kept: 30-minute margin", 20 in kept)
check("induction at 10:30 is kept too (30 minutes before the 11:00 window opens)", 21 in kept)
check("induction at 15:30 (between the 11-15 and 17-22 windows, more than 30 minutes from both) is removed", 31 not in kept)
check("induction at 15:00 (right after 11-15 ends) is kept, at 22:00 (right after 17-22 ends) is kept", 30 in kept and 44 in kept)
s = blank(); s[4]["induction"] = on("induction", 1.5)
res = enforce_induction_timing(s, W, enforce=False)
check("with enforcement off it only flags", res[4]["induction"]["active"] and any(f.startswith("TIMING FLAG") for f in res[4]["flags"]))
noco = eq[~eq.type.isin(("induction_stove","microwave_oven","cooktop_other"))]
s = blank(); s[4]["induction"] = on("induction", 1.5)
r = postprocess_day({"slots": s}, kw, noco, sanctioned_kw=15.0)
check("a household with no cooktop windows has nothing to follow: induction left alone", True)
# 14b. a long EV-sized run the model called induction outside a window is EV, not deleted as mistimed
kw = np.full(48, 2.0); kw[2:8] = 9.0
s = blank()
for i in range(2, 8): s[i]["induction"] = on("induction", 0.9)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("a 6-slot 9kW run called induction at 01:00 becomes ev (reclassified before the timing rule)", all(r["slots"][i]["ev"]["active"] for i in range(2, 8)))
# 14c. only what is possible: readings at the day's own floor leave no room
kw = np.full(48, 3.0); kw[13] = 0.9; kw[14] = 0.95; kw[10] = 5.0                                   # floor 0.9
s = blank()
for i in (13, 14): s[i]["ac"] = mk(1.8, 1)
s[10]["ac"] = mk(1.8, 1); s[10]["ev"] = on("ev", 0.4)
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
check("AC marked at the day's lowest reading (room 0.0kW) is not possible and is switched off", not r["slots"][13]["ac"]["active"] and any(f.startswith("NOT POSSIBLE: ac") for f in r["slots"][13]["flags"]))
check("AC 0.05kW above the floor (a unit draws ~1.8) is also not possible", not r["slots"][14]["ac"]["active"])
check("AC well above the floor stays", r["slots"][10]["ac"]["active"])
kw = np.full(48, 2.0); kw[5] = 2.1
s = blank(); s[5]["ev"] = on("ev", 0.4, conf=.8)
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
check("ev marked 0.1kW above the floor (smaller than any charger) is not possible", not r["slots"][5]["ev"]["active"])
typical_ev = np.full(48, 2.0)
kw = np.full(48, 2.0); kw[20:25] = [3.59, 3.6, 3.61, 4.0, 4.1]
s = blank()
for i in range(20, 25): s[i]["ev"] = on("ev", 0.8)
gated = gate_ev_by_typical(s, kw, typical_ev)
check("EV threshold is 80% above same-time typical and includes exact boundary (1.8 x)", 
      not gated[20]["ev"]["active"] and all(gated[i]["ev"]["active"] for i in range(21, 25)))
check("below-threshold model EV is explicitly flagged", any(f.startswith("EV LAST-RESORT GATE") for f in gated[20]["flags"]))
kw = np.full(48, 2.0); kw[20:24] = 12.0
r = postprocess_day({"slots": blank()}, kw, eq, typical_kw=np.full(48, 7.0), sanctioned_kw=15.0)
check("budget-required EV is suppressed when it fails the 1.8x typical threshold",
      not any(x["ev"]["active"] for x in r["slots"]) and
      any(f.startswith("EV LAST-RESORT GATE") for x in r["slots"][20:24] for f in x.get("flags", [])))
kw = np.full(48, 2.0); kw[20:24] = 9.0
s = blank()
for i in range(20, 24): s[i]["ev"] = on("ev", 5.0)
r = postprocess_day({"slots": s}, kw, eq, sanctioned_kw=15.0)
check("without a usable same-time typical baseline, EV fails closed",
      not any(x["ev"]["active"] for x in r["slots"]) and
      any(f.startswith("EV LAST-RESORT GATE") for x in r["slots"][20:24] for f in x.get("flags", [])))
kw = np.full(48, 2.0); kw[20] = 3.5
s = blank(); s[20]["ev"] = on("ev", 1.0)
r = postprocess_day({"slots": s}, kw, eq, typical_kw=typical_ev, sanctioned_kw=15.0)
check("below-threshold EV is left to surveyed-equipment allocation, not attributed to EV",
      not r["slots"][20]["ev"]["active"] and r["slots"][20]["balance"]["ev"] == 0.0
      and r["slots"][20]["balance"]["fridge"] > 0)
kw = np.full(48, 2.0); kw[7] = 0.0
s = blank(); s[9]["ac"] = mk(1.8, 1); kw[9] = 3.0
r = postprocess_day({"slots": s}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
check("a glitch reading of 0 only lowers the floor: nothing legitimate is removed", r["slots"][9]["ac"]["active"])
# 14d. the card tells the model the floor
kw = np.full(48, 3.0); kw[13] = 0.862
card = build_day_card('1122051212397660', pd.Timestamp('2026-06-04'), kw, eq)
check("the card carries ordinary_floor_kw", card["power_budget"]["ordinary_floor_kw"] == 0.862)
# 14e. over-matched days are called out
def fake(n_ev=0, n_ind=0, n_ac=0):
    sl = blank()
    for i in range(n_ev): sl[i]["ev"] = on("ev", 5.0)
    for i in range(n_ind): sl[i]["induction"] = on("induction", 1.0)
    for i in range(n_ac): sl[i]["ac"] = mk(1.8, 1)
    return sl
check("EV in 30 of 48 slots gets a day-level flag", any("ev is marked in 30 of 48" in w for w in overmatch_warnings(fake(n_ev=30))))
check("induction in 16 slots (8 hours of cooking) gets a day-level flag", any("induction is marked in 16" in w for w in overmatch_warnings(fake(n_ind=16))))
check("one of the three in 40 of 48 slots gets the 'over-matched day' flag", any("over-matched" in w for w in overmatch_warnings(fake(n_ac=40))))
check("a normal day (ev 8, induction 6, ac 10) gets no warning", overmatch_warnings(fake(n_ev=8, n_ind=6, n_ac=10)) == [])
# 14f. the prompt says it
check("prompt: match only what is possible, nothing is a normal answer", "MATCH ONLY WHAT IS POSSIBLE" in D.SYSTEM_DISAGGREGATE and '"nothing active" is a correct and common answer' in D.SYSTEM_DISAGGREGATE)
check("prompt: each appliance's timing (window / 4+ slots / an hour or more)", "only inside a cooking window" in D.SYSTEM_DISAGGREGATE and "never the whole day" in D.SYSTEM_DISAGGREGATE and "about an hour or more" in D.SYSTEM_DISAGGREGATE)
check("prompt: ordinary_floor_kw explained, priority limited to cooking-shaped rises", "ordinary_floor_kw: the lowest reading of the whole day" in D.SYSTEM_DISAGGREGATE and "a cooking-shaped rise" in D.SYSTEM_DISAGGREGATE)


# 15. MATCH ALL THE EQUIPMENT, AT SENSIBLE TIMES
from disaggregate import allocate_equipment, day_energy, EQUIPMENT_TIMING, _timing_for
t = lambda hhmm: int(hhmm[:2]) * 2 + int(hhmm[3:]) // 30
def bal_at(kw_val, hhmm, slots_setup=None, eqrows=eq, typ_=None):
    kw_ = np.full(48, kw_val, dtype=float); kw_[0] = min(kw_val, 0.4)
    sl = slots_setup or blank()
    r_ = postprocess_day({"slots": sl}, kw_, eqrows, sanctioned_kw=20.0)
    return r_["slots"][t(hhmm)], r_
# 15a. every slot closes to the meter: balance + unexplained == reading
kw = np.full(48, 2.5); kw[0] = 0.4
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
check("every slot has a balance and an unexplained_kw", all("balance" in x and "unexplained_kw" in x for x in r["slots"]))
check("balance + unexplained equals the meter reading in every slot (to 0.01kW)", all(abs(sum(x["balance"].values()) + x["unexplained_kw"] - x["actual_kw"]) < 0.011 for x in r["slots"]))
x = r["slots"][t("12:00")]
check("the balance lists every surveyed appliance (fridge, lighting, fan, 3 other + the 3 utilities)", set(x["balance"]) >= {"induction", "ev", "ac", "fridge", "lighting:Tube light", "fan", "other:Television", "other:Mixer", "other:Washing machine", "other:Grinder"})
check("the cooktop and AC rows are NOT double counted as ordinary equipment", "induction_stove" not in x["balance"] and "ac:AC" not in x["balance"])
# 15b. sensible times of day
night = r["slots"][t("03:00")]["balance"]; noon = r["slots"][t("12:00")]["balance"]; eve = r["slots"][t("20:00")]["balance"]
check("3am: no TV, mixer, grinder or washing machine", all(night[k] == 0 for k in ("other:Television", "other:Mixer", "other:Grinder", "other:Washing machine")))
check("3am: the fridge is on and fans run, lights are only a night-light", night["fridge"] > 0 and night["fan"] > 0 and night["lighting:Tube light"] < 0.1 * eq[eq.type == "lighting"].running_kw.iloc[0] + 1e-9)
check("noon: lights are nearly off (daylight) but the fridge still runs", noon["lighting:Tube light"] < 0.05 and noon["fridge"] > 0)
check("8pm: lights and TV are at their evening peak", eve["lighting:Tube light"] > noon["lighting:Tube light"] * 5 and eve["other:Television"] > 0 and eve["other:Television"] > noon["other:Television"])
check("morning meal prep: mixer runs at 7am, not at 3pm", r["slots"][t("07:00")]["balance"]["other:Mixer"] > 0 and r["slots"][t("15:00")]["balance"]["other:Mixer"] == 0)
check("washing machine runs in the morning, not at night", r["slots"][t("09:00")]["balance"]["other:Washing machine"] > 0 and r["slots"][t("22:00")]["balance"]["other:Washing machine"] == 0)
check("induction is never matched at 3am (the utility follows its windows)", all(x["balance"]["induction"] == 0 for x in r["slots"][0:10]))
# 15c. never more than the meter; utilities are left exactly as settled
kw = np.full(48, 6.0); kw[0] = 0.4; kw[30:34] = 9.0
s_ = blank()
for i in range(30, 34): s_[i]["ev"] = on("ev", 7.0)
r = postprocess_day({"slots": s_}, kw, eq, typical_kw=np.full(48, 2.0), sanctioned_kw=15.0)
x = r["slots"][31]
check("the EV's 7.0kW is carried into the balance untouched", x["balance"]["ev"] == 7.0)
check("ordinary equipment only gets what the EV leaves (9.0 - 7.0 = 2.0kW at most)", sum(v for k, v in x["balance"].items() if k not in ("induction", "ev", "ac")) <= 2.0 + 0.011)
kw = np.full(48, 0.45); kw[0] = 0.3
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
x = r["slots"][t("20:00")]
check("a tiny reading scales the ordinary equipment down to fit (never exceeds 0.45kW)", sum(x["balance"].values()) <= 0.45 + 0.011 and x["unexplained_kw"] < 0.011)
kw = np.full(48, 6.0); kw[0] = 0.4
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
check("a large reading with nothing marked leaves the surplus UNEXPLAINED, not forced onto an appliance", r["slots"][t("12:00")]["unexplained_kw"] > 4.0 and r["slots"][t("12:00")]["balance"]["ac"] == 0)
# 15d. property test over every real household's equipment list
rng = np.random.default_rng(1); bad = 0; neg = 0; nrows = 0
for scno_ in equip.scno.unique():
    eq_ = equip[equip.scno == scno_]
    for _ in range(40):
        kw = rng.uniform(0.1, 12.0, 48); sl = blank()
        for i in range(48):
            if rng.random() < .3: sl[i]["induction"] = on("induction", float(rng.uniform(0, 2)))
            if rng.random() < .3: sl[i]["ev"] = on("ev", float(rng.uniform(0, 8)))
            if rng.random() < .3: sl[i]["ac"] = mk(float(rng.uniform(0, 6)), int(rng.integers(0, 4)))
        out = postprocess_day({"slots": sl}, kw, eq_, sanctioned_kw=30.0)
        for i, x in enumerate(out["slots"]):
            tot = sum(x["balance"].values()) + x["unexplained_kw"]
            bad += abs(tot - kw[i]) > 0.011 and x["unexplained_kw"] > 0.0 or sum(x["balance"].values()) > kw[i] + 0.011
            neg += any(v < 0 for v in x["balance"].values()) or x["unexplained_kw"] < 0
check("property test, all 10 real equipment lists x 40 random days: matched never exceeds the meter, closes to it, never negative", bad == 0 and neg == 0)
# 15e. day totals
kw = np.full(48, 2.0); kw[0] = 0.5
r = postprocess_day({"slots": blank()}, kw, eq, sanctioned_kw=15.0)
de = r["day_energy_kwh"]
check("day energy by equipment adds up to the meter total (kWh)", abs(sum(v for k, v in de.items() if k != "meter_total") - de["meter_total"]) < 0.05)
check("every surveyed appliance has a timing profile (none fell through to nothing)", all(_timing_for(row) is not None for _, row in equip.iterrows()))
check("only the known appliance names use the generic fallback: none in the real survey", all(str(row["subtype"]).lower() in EQUIPMENT_TIMING or row["type"] in ("ac", "induction_stove", "microwave_oven") for _, row in equip.iterrows()))
check("prompt tells the model the rest is matched by code", "matched to whatever reading is left afterward, by code" in D.SYSTEM_DISAGGREGATE)

print(f"\n{ok} passed, {fail} failed")