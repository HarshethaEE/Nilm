"""Per-timestamp appliance mapping, using the reasoning model.

REDESIGNED to a NARROWER task than a first version attempted. That first
version asked the model to fully account for EVERY appliance's share of
every slot's energy (attributed_kw + unexplained_kw == kw, for a whole
active_equipment array per slot). In practice this was consistently too
hard for a small model: fridge got nonsense trend values, AC gamed its
own ceiling to zero out unexplained_kw, and worst - slots with clearly
elevated readings sometimes got NOTHING attributed and unexplained_kw
left at 0.00, silently dropping real consumption from the accounting
entirely. Every one of those bugs traced back to the same root cause:
forcing a full multi-appliance energy balance is a much harder task than
the actual goal requires.

The actual goal is narrower: know when INDUCTION (primary) and EV
(secondary) are running. So the model's job is narrower too - for each
slot, answer two focused questions ("is induction active here, and how
confident", "is ev active here, and how confident"), using the rest of
the known equipment (fridge, ac, etc.) as ELIMINATION CONTEXT rather
than something it has to precisely account for. typical_kw_this_slot and
recent_14d already reflect this household's normal blend of fridge/ac/
etc. at each hour (they're computed from real history, baseline and all)
- the model doesn't need to re-derive that baseline appliance-by-appliance
every time, it just needs to judge whether TODAY's excess over that
baseline looks like induction, looks like ev, or looks like neither
(ordinary variation, a plausible AC session, anything else unsurveyed).

This removes the entire "unexplained_kw must add up" class of bugs by
removing the requirement that produced them - there is no longer
anything for the model to force to a specific total.

Design choice worth restating: the model is called ONCE PER CONSUMER PER
DAY (48 slots at a time), not once per 30-minute timestamp. This is not
a cost shortcut - judging whether a run of slots forms a plausible
EV-length plateau, or whether an induction burst is genuinely short,
needs the model to see adjacent slots together.

Flow per (consumer, day):
  1. Build the day's observation: 48 actual kW readings + household
     context (equipment list, typical/recent-14d baselines, ev_history/
     induction_history, boundary context across midnight).
  2. Retrieve relevant reference chunks from rag_store (appliance timing
     and duration priors - reuses the same store judge.py draws on).
  3. One model call: for every slot, is induction active, is ev active,
     each with a confidence, an attributed_kw, and a trend.
  4. Code-level guardrails: physical ceilings, EV minimum duration,
     induction maximum duration, and a trend cross-check - flagged, not
     silently corrected (same "trust but verify" pattern throughout).
"""
import json, os
import numpy as np, pandas as pd
from judge_config import RAG_TOP_K
from bedrock_client import converse_json
from config import OUT_PATH
from rag_store import RagStore, build_retrieval_query, format_search_results

# A real EV session runs for hours; a 1-slot "ev" guess is suspect.
EV_MIN_DURATION_SLOTS = 4        # ~2 hours
# A real induction/cooktop session is short (10-45 min); a run staying
# "active" for many consecutive slots is more likely something else
# (ac, an unsurveyed appliance) coincidentally overlapping a meal window.
INDUCTION_MAX_DURATION_SLOTS = 7  # ~3.5 hours - a full multi-dish meal-prep session can
                                    # legitimately run this long; flag only well beyond that
# Soft ceiling for "ev" (unsurveyed, so no running_kw_total of its own) -
# the top of the 4-wheeler-fast reference class.
# Soft ceiling for a HOME ev charging reading - just above the 7.2kW Level 2
# home charger, the standard fast home installation in India. Anything
# meaningfully above this is public/DC-fast territory, never a residential
# meter reading, so a household's own confirmed strongest_kw is the only
# thing allowed to push a specific household's ceiling higher (see the
# ev_ceiling = max(EV_SOFT_CEILING_KW, strongest_kw * 1.1) pattern below).
EV_SOFT_CEILING_KW = 7.8
EV_TYPICAL_MIN_MULTIPLE = 1.8
COOKTOP_TYPES = ("induction_stove", "microwave_oven", "cooktop_other")

# --- power budget / boundary tuning ---------------------------------------
# Nameplate sums are UPPER bounds on what a household can draw, so a reading
# that exceeds them at all is strong evidence something else is running;
# the small tolerance is only for meter noise.
BUDGET_TOL = 1.02
# A sustained reading at/above this fraction of "every AC unit AND all other
# equipment flat out at once" is implausible for hours - flagged, not marked.
NEAR_MAX_FRAC = 0.85
# Neighbouring slots within this fraction of a budget-required run's mean
# are treated as the same plateau when marking it.
PLATEAU_EXTEND_FRAC = 0.75
# Adjacent-day readings count as "the same level" within this fraction.
BOUNDARY_PLATEAU_TOL = 0.35
BOUNDARY_MIN_SLOTS = 6
BOUNDARY_MAX_SLOTS = 24
# True: a run that exceeds the whole power budget for >= EV_MIN_DURATION_SLOTS
# (counting a plateau continuing across midnight) is marked ev in code.
# False: it is only flagged.
AUTO_MARK_EV_WHEN_REQUIRED = True
# The model's decisions no longer use this household's history (trend), so
# the history blocks are not sent to it. Code-side checks still use them.
INCLUDE_HISTORY_IN_CARD = False
# Induction priority inside cooking windows. An elevation over typical that a
# running ev/ac does not already account for, at least this big, is credited
# to induction first (up to its rating). False: only flagged.
AUTO_CREDIT_INDUCTION_IN_WINDOWS = True
INDUCTION_CREDIT_MIN_KW = 0.3
INDUCTION_CREDIT_CONFIDENCE = 0.4
# A run this flat (max-min within this fraction of its mean), lasting the EV
# minimum, and this many times above "ordinary equipment + one AC unit", is
# charger-shaped: AC cycles and steps, it doesn't hold a level for hours.
# Follow the timings. The survey windows are followed with a 30-minute margin
# either side (a meal starts a little before / ends a little after the stated
# hours, and a reading covers a whole half hour); induction outside that is
# removed. False: only flagged.
ENFORCE_INDUCTION_WINDOWS = True
# Credited (code) induction must be cooking-shaped: a run whose strongest slot
# is at least a set fraction of the cooktop's rating over typical, and no
# longer than a meal. A low flat rise across a window is ordinary background,
# not cooking.
INDUCTION_CREDIT_MAX_RUN = 7            # matches INDUCTION_MAX_DURATION_SLOTS so the duration flag doesn't fire
# Fraction of the cooktop's rating the strongest slot of a run must reach over
# typical to be credited as cooking (was a hard-coded 0.5; lowered so a real
# but modest burst inside a window is not left "Unexplained").
INDUCTION_CREDIT_PEAK_FRAC = 0.0   # no "peak" gate: any in-window rise >= MIN_KW is credited to induction
# A single in-window slot dipping between two credited-eligible slots is
# bridged when its own room is at least this much, so one meal isn't split
# into fragments that each fail the peak test.
INDUCTION_CREDIT_BRIDGE_KW = 0.25
# Match only what is possible: a utility is only possible in a slot if the
# reading is at least this far above the day's own lowest reading (what
# ordinary equipment alone draws). AC needs half a unit's draw.
MIN_DRAW_KW = {"induction": 0.3, "ev": 0.3}
AC_MIN_UNIT_FRACTION = 0.5
# An over-matched day: most hours of a normal day have none of the three.
DAY_MAX_EV_SLOTS = 24                   # a charge lasts hours, not the whole day
DAY_MAX_INDUCTION_SLOTS = 14            # 7 hours of cooking in one day
DAY_MAX_ANY_FRACTION = 0.75
FLAT_PLATEAU_SPREAD = 0.12
FLAT_PLATEAU_MARGIN = 1.3

# --- cross-day continuity / EV timing lean --------------------------------
# A charge may taper; keep following the boundary level while the reading
# stays at or above this fraction of it.
CONTINUITY_FLOOR_FRAC = 0.6
# Soft prior: EV sessions usually START in the evening / at night.
EV_LEAN_START_HR = 17.0
# ...or within this many hours of THIS household's own median_start_hr.
EV_LEAN_WINDOW_H = 3.0
# A lean lowers confidence; it is never a veto.
EV_LEAN_CONF_MULT = 0.7
# Ordinary-equipment calibration: household-specific SCALE on the assumed
# time-of-day SHAPE, clipped so one odd day can't swing it wildly.
CALIB_MIN, CALIB_MAX = 0.6, 1.8
CALIB_MIN_QUIET_SLOTS = 8

# --- EV windows -----------------------------------------------------------
# Hours of the day in which EV is actively looked for, half-open [start, end).
# 00:00-09:00 covers overnight charging and a charge finishing in the morning;
# 18:00-23:30 covers arriving home and plugging in. Inside these windows, any
# headroom (reading - the day's floor - ac - induction - a small allowance for
# ordinary equipment) that lasts EV_MIN_DURATION_SLOTS or more is credited to
# ev. Outside them nothing changes: the model / budget rules still decide.
EV_WINDOWS_HR = [(0.0, 9.0), (18.0, 23.5)]
# True: headroom runs in the windows are marked ev in code (low confidence,
# flagged "EV CREDITED"). False: only flagged ("EV HEADROOM FLAG").
AUTO_CREDIT_EV_IN_WINDOWS = True
# Least headroom (kW) in a slot worth crediting to ev.
EV_CREDIT_MIN_KW = 0.3
# Low on purpose: this is "there is room for an EV here", not proof of one.
EV_CREDIT_CONFIDENCE = 0.4
# Slack for ordinary equipment (fans, TV, lights...) running above the day's
# lowest reading. Raise it if a household's night baseline is genuinely higher
# than its daytime floor (otherwise ordinary load gets labelled EV).
EV_ORDINARY_ALLOWANCE_KW = 0.3


def _in_ev_window(i):
    """Is half-hour slot i (0-47, slot i starts at i/2 hours) inside an EV window?"""
    h = i / 2.0
    return any(a <= h < b for a, b in EV_WINDOWS_HR)


_APPLIANCE_CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "active": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "attributed_kw": {"type": "number", "minimum": 0},
        # Only meaningful at the first/last hours of the day: does this run
        # carry over from the previous day / continue into the next?
        "trend": {"enum": ["within_day", "carried_in", "carried_out", "carried_both",
                            "insufficient_history"]},
    },
    "required": ["active", "confidence", "attributed_kw", "trend"],
}

_AC_CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "active": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "attributed_kw": {"type": "number", "minimum": 0},
        "units_running": {"type": "integer", "minimum": 0, "maximum": 12},
    },
    "required": ["active", "confidence", "attributed_kw", "units_running"],
}

DAY_SLOT_SCHEMA = {
    "type": "object",
    "properties": {
        "time": {"type": "string"},
        # ORDER MATTERS: a strict schema is generated in property order. With
        # reasoning last, the model committed to induction/ev/ac first and
        # only then "thought" - so its reasoning could not change its answer
        # (seen: 16 of 48 slots where the reasoning's verdict, e.g. "AC
        # active", contradicted the fields already written). Reasoning first
        # lets it actually decide, and the fields follow from it.
        "reasoning": {"type": "string"},
        "induction": _APPLIANCE_CALL_SCHEMA,
        "ev": _APPLIANCE_CALL_SCHEMA,
        "ac": _AC_CALL_SCHEMA,
    },
    "required": ["time", "reasoning", "induction", "ev", "ac"],
}

DAY_SCHEMA = {
    "type": "object",
    "properties": {
        "slots": {"type": "array", "items": DAY_SLOT_SCHEMA, "minItems": 48, "maxItems": 48},
    },
    "required": ["slots"],
}

# Two focused calls per slot (induction, ev) plus reasoning - noticeably
# smaller than the old full-equipment-array design, but keep real
# headroom regardless; a full day's worth of reasoning text adds up.
DAY_MAX_TOKENS = 12000

# Day-mapping uses a higher temperature than the verdict call (TEMPERATURE
# in judge_config.py, kept low for that). A very low temperature combined
# with a long, repetitive 48-item JSON structure is close to textbook
# conditions for degenerate repetition - a real test run at 0.2 produced
# the exact same boilerplate reasoning for every single slot.
DAY_TEMPERATURE = 0.5

SYSTEM_DISAGGREGATE = """You are looking at ONE household's electricity meter readings for ONE day (48 readings, 30 minutes apart, midnight to midnight). For EACH slot decide whether an INDUCTION/COOKTOP session is running, whether an EV is charging, and whether AC is running. More than one can be on at once. You are NOT accounting for every appliance's exact share - only these three, approximately; the rest of the surveyed equipment (fridge, lights, fans, TV, mixer, grinder, washing machine, motor) is matched to whatever reading is left afterward, by code, at sensible times of day. You have the household's equipment list (from a survey), a precomputed power_budget, and search results with reference facts about how appliances typically behave.

PRIORITY: finding induction is the main purpose of this analysis. Inside a cooking window (in_cooking_window=true) decide induction FIRST for every slot, before EV and AC: a cooking-shaped rise - about 0.3kW or more over typical_kw_this_slot that a running EV or AC does not already account for, forming a burst or a meal - is credited to induction first, up to its rating. Do not invent a higher "induction threshold", and do not write a real cooking-shaped rise off as background noise. EV and AC are judged on what is left.

MATCH ONLY WHAT IS POSSIBLE. You are NOT expected to explain every hour: most slots of a normal day have none of the three, and "nothing active" is a correct and common answer. Follow each appliance's timing: induction only inside a cooking window, as a burst of 10-45 minutes or a meal of at most about 3 hours - never a whole window; EV only as a sustained plateau of 4 or more slots (a charge lasts a few hours, never the whole day); AC only as a run of about an hour or more, and only when the reading is clearly above ordinary_floor_kw. A low, flat reading close to ordinary_floor_kw is ordinary equipment alone - mark nothing.

For EVERY slot, work through these checks IN ORDER, and let your reasoning show which ones decided the verdict:

1. READING AND BASELINE. Note the actual kw vs typical_kw_this_slot (this household's own median at this time) and the recent_14d band. Typical already contains anything this household does regularly, so "no surge above typical" does NOT mean nothing is running - judge the ABSOLUTE reading against power_budget instead:
   - non_ac_non_target_max_kw: fridge, lights, fans and other equipment, all on at once.
   - ac_total_kw / ac_units / ac_unit_kw: the AC ceiling, unit count and per-unit draw.
   - induction_max_kw: the cooktop's rating.
   - ordinary_floor_kw: the lowest reading of the whole day - what ordinary equipment alone draws. A reading at, or within about half a kW of, this floor leaves no room for induction, EV or AC; only the part above it can be one of them.
   - max_ac_plus_other_kw: the most AC plus ordinary equipment could ever draw together. A reading above it (with in_cooking_window=false) cannot be AC plus ordinary equipment - it needs an EV. times_above_max_without_ev lists the slots above even the budget that includes cooking; those need an EV (or are a data error).
   - Being BELOW max_ac_plus_other_kw proves nothing about EV: it only means AC and ordinary equipment could explain the reading in principle. A flat, steady plateau below it is still EV (see AC and EV below).
   - A reading that stays near max_ac_plus_other_kw for hours would need nearly every AC unit and all other equipment flat out for hours - not plausible; consider EV.

2. INDUCTION - THE PRIORITY. The survey_confirmed_windows are the strongest timing evidence. Every reading has in_cooking_window (true/false), already worked out for you from those windows: use it exactly as given and never work out window membership from the time ranges yourself. A reading with no in_cooking_window field belongs to a household with no confirmed window.
   a) attributed_kw is the power averaged over the WHOLE 30-minute slot, not the nameplate: a 15-minute burst on a 1.8kW cooktop averages about 0.9kW. It can never exceed running_kw_total. A modest elevation inside a window is real evidence even when attributed_kw is small.
   b) A full meal is several dishes over 1-3 hours, so a run of elevated slots inside a window, stepping up and down, is normal. Treat a run as suspicious only when it runs well past the window edges or is too large for cooking plus AC.
   c) With in_cooking_window=false it is weak evidence; do not carry an attribution across a window edge without a reason.
   d) sessions_per_day is a rough average, not a ceiling.
   e) With in_cooking_window=true, a high ACTUAL reading can be enough on its own - the regular meal may already be part of typical.
   f) Commit: with in_cooking_window=true and real excess, when step 4's EV does not apply, set active=true (cap at the rating; the rest is AC or something else). Never write "could be induction" and leave it false.
   Check step 4 first: a long steady charger-class run is EV even inside a window - but inside a window, ANY explanation that includes induction (induction alone, induction+ac, induction+ev, or all three) is preferred over one that leaves it out. When in doubt between "ev/ac alone" and "ev/ac + induction" in an in-window slot with a rise above the steady level, choose the one with induction.

3. AC. AC needs positive evidence - it is NOT the default explanation for anything unexplained.
   - Check the remaining load after ordinary surveyed equipment and any supported induction/EV, using adjacent slots to decide whether an AC run is plausible. A reading close to typical_kw_this_slot does not rule AC out: this household's usual baseline may already include regularly used AC.
   - Consider AC at any hour, including overnight. A run of 2 or more consecutive slots with a plausible residual AC draw is stronger evidence than an isolated spike; cycling, ramping, or a step consistent with one or more surveyed units can support it.
   - units_running can never exceed ac_units, and ac attributed_kw can never exceed ac_total_kw. Estimate units_running from how many ac_unit_kw-sized steps the excess fits (an excess of about 2 x ac_unit_kw = 2 units). Approximate is fine; it does not have to add up exactly.
   - AC draw is NOT quantized to clean multiples of ac_unit_kw. A unit that just switched on draws less than its steady-state amount for the first several minutes (compressor starting up) - a genuine AC contribution can be any amount from near-zero up to ac_unit_kw, not only 0 or a full unit. Do not rule AC out just because the excess doesn't cleanly match a whole number of units; a partial, ramping unit is a normal reading. Round units_running to the nearest whole number for reporting, but let attributed_kw reflect the actual partial draw.
   - AC usually runs for at least an hour, so lean toward AC for a run of 2 or more consecutive elevated slots and away from AC for a single isolated slot (more likely cooking or noise).
   - A real AC reads highest in its first slot or two (startup), then steps down and varies as it cycles. A step of about one ac_unit_kw as another unit turns on or off is a strong AC sign. A flat, steady plateau for hours is NOT AC - that is EV.
   - AC can run at the same time as induction and EV, but it does NOT have to be - a plausible AC excess is a complete answer on its own, especially overnight or outside any cooking window when nothing else is likely running. Do not write a reading off as AC when it is above what AC and ordinary equipment can produce (step 1).
   - Commit: once an excess plausibly fits AC (within ac_total_kw, a run of 2+ consecutive slots, magnitude matching some number of units including a partial/ramping one), set ac active=true. Do not conclude in your reasoning that AC explains it and then still leave ac inactive or mark verdict "none" - if you have just said it fits, mark it active.

4. EV - LAST RESORT. First explain the reading with the surveyed equipment and any supported induction/AC. EV may be considered only when the actual reading is at least 1.8 times typical_kw_this_slot (80% above this household's same-time usual median) AND the shape is a sustained, roughly flat run of at least 4 consecutive slots (2 hours; a run at a day edge may be shorter only if step 5 confirms continuity). This threshold is mandatory, including for a run carried across midnight; if typical_kw_this_slot is absent, invalid, or zero, do not mark EV. A reading below the threshold is explained by surveyed equipment / induction / AC where supported, or left unexplained - never assign it to EV. Above the threshold, EV is still only a last resort: AC and ordinary surveyed equipment must not plausibly explain the remaining level. Typical home charger classes - about 0.3-1.5kW (2-wheeler), 3.0-3.6kW (4-wheeler slow), 6.3-7.6kW (4-wheeler fast) - are common ranges, not requirements. Never call EV for a 1-3 slot isolated reading. EV sessions usually START in the evening or at night (about 17:00 onward); an earlier start is possible but less certain.
   EV WINDOWS. Every reading has in_ev_window (true/false), already worked out for you: use it exactly as given. These are the hours EV is actively looked for (overnight and evening). With in_ev_window=true, work out headroom = kw - ordinary_floor_kw - your AC attribution - your induction attribution, and also leave about 0.3kW for ordinary equipment (fans, TV). If that headroom is 0.3kW or more and holds for 4 or more consecutive in_ev_window slots, set ev active=true with attributed_kw = the headroom (cap it at what the reading leaves). Do NOT explain such a run away as "AC and ordinary equipment" unless step 3's AC evidence is really there (ramp-up, steps of about ac_unit_kw, cycling); a steady level with room left after AC is EV. AC and EV can both be on: give AC only what its steps justify and EV the rest. The 4-slot minimum still applies; "nothing active" is still right when headroom is under 0.3kW or the run is shorter than 4 slots.

5. EDGES AND TREND. The previous and next day matter only here. If prev_day_tail_kw / next_day_head_kw are present, check them BEFORE deciding the first and last slots, every time. A steady high reading at 00:00 that continues a similarly steady prev_day_tail_kw is the SAME session continuing - keep it EV (an EV session does not become AC because the date changed), cite the actual numbers, and set trend=carried_in for that run. If the first slots stay within about 40% of the last prev_day_tail_kw reading and that tail was a steady plateau, the label MUST match the previous evening's: never call the same level EV at 23:30 and AC at 00:00. If the last slots are steady and next_day_head_kw continues them, the session runs past this day's end: set trend=carried_out and do not apply the 4-slot minimum. Use nothing about other days for the middle of the day. Set trend=within_day for every other active slot and insufficient_history when nothing is active.

6. STACKING, ESPECIALLY WHEN A COOKING WINDOW OPENS. Induction, EV and AC can all be on at once, and each keeps running until the readings say it stopped - an appliance does not turn off because a cooking window starts. If EV and/or AC were running just before a window opens (for example EV and AC through 16:30, window opening at 17:00), keep them running and, when in_cooking_window=true and the reading leaves room, ADD induction on top; do not swap one appliance for another. When the reading could be EV + induction, induction + AC, or all three, lean toward including induction and say in the reasoning which combinations are possible (for example "ev+ac continue; induction may be stacked on top - ev+induction or induction+ac also fit"). This applies even when the excess alone looks low for induction: a modest excess inside a window is often induction PLUS a small, partially-ramping AC draw (see step 3), not induction alone or AC alone - split it between the two rather than forcing the whole amount onto whichever fits better. Hard limit: the attributed_kw of induction, ev and ac together can NEVER exceed the slot's actual kw. If they would, lower AC first, then EV; never raise them past the reading. EV still needs 4 or more slots (step 4), induction still cannot exceed its rating, and a reading above max_ac_plus_other_kw still needs an EV. Stop adding induction once it would have been active for more than about 7 slots in a row. With in_cooking_window=false there is no lean.

Rules:
- induction attributed_kw <= running_kw_total; ac attributed_kw <= ac_total_kw; the attributed_kw of induction, ev and ac together must never exceed the slot's actual kw.
- When active=false set attributed_kw to 0 (and units_running to 0) and confidence low.
- Each slot's reasoning MUST cite the actual numbers you used (kw vs typical, the window, power_budget, or the unit step) - never generic text that could apply to any slot.
- Use only the equipment list, power_budget, readings, search results and the prev/next day readings.
- Within each slot object write the reasoning FIRST, in under 35 words, ending with a short verdict such as 'verdict: induction+ac'; then set induction, ev and ac to match that verdict exactly. Do not change your mind after stating the verdict.
- Return exactly 48 slot objects, one per half-hour, in order starting at 00:00."""


def _call_day(user_msg):
    return converse_json(
        SYSTEM_DISAGGREGATE,
        user_msg,
        DAY_SCHEMA,
        "day_mapping",
        max_tokens=DAY_MAX_TOKENS,
        temperature=DAY_TEMPERATURE,
    )


def _plateau_len(kw_nearest_first, tol=BOUNDARY_PLATEAU_TOL):
    """How many consecutive readings, starting at the one nearest the day
    boundary and walking away from it, stay within tol of that nearest
    reading - i.e. how long a steady level lasts."""
    if not kw_nearest_first:
        return 0
    ref = kw_nearest_first[0]
    n = 0
    for kw in kw_nearest_first:
        if abs(kw - ref) <= tol * max(ref, 1e-9):
            n += 1
        else:
            break
    return n


def _close(a, b, tol=BOUNDARY_PLATEAU_TOL):
    """Two readings count as 'the same level' if within tol of the larger."""
    return abs(a - b) <= tol * max(a, b, 1e-9)


def build_boundary_context(df, scno, date, n_slots=BOUNDARY_MIN_SLOTS, max_slots=BOUNDARY_MAX_SLOTS):
    """Raw actual kW (no model call, no solving - just the readings
    themselves) from the PREVIOUS calendar day's end and the NEXT calendar
    day's start. This is the only place the model sees anything about other
    days: it lets a session that straddles midnight be recognised as ONE
    continuing event instead of being re-diagnosed on each side.
    ADAPTIVE length: at least n_slots on each side, extended (up to
    max_slots) for as long as the level stays steady - a real overnight
    charge can run 8-12+ slots past midnight, and a fixed 6-slot window
    cut those off.
    Returns (prev_tail, next_head), each a list of
    {"time": "HH:MM (prev day)"/"(next day)", "kw": ...} - prev_tail oldest
    first, next_head nearest-the-boundary first - or None if that adjacent
    day's data isn't available."""
    def _side(target_date, take_last):
        day = df[(df.scno == scno) & (df.ts.dt.normalize() == target_date)].sort_values("ts")
        if len(day) != 48:
            return None
        pool = day.tail(max_slots) if take_last else day.head(max_slots)
        kws = [float(k) for k in pool.kw]
        nearest_first = list(reversed(kws)) if take_last else kws
        take = min(max_slots, max(n_slots, _plateau_len(nearest_first) + 2))
        rows = day.tail(take) if take_last else day.head(take)
        label = "prev day" if take_last else "next day"
        return [{"time": f"{ts.strftime('%H:%M')} ({label})", "kw": round(float(kw), 3)}
                for ts, kw in zip(rows.ts, rows.kw)]

    prev_tail = _side(date - pd.Timedelta(days=1), take_last=True)
    next_head = _side(date + pd.Timedelta(days=1), take_last=False)
    return prev_tail, next_head


def compute_power_budget(eq_rows):
    """What this household's DECLARED equipment could physically draw,
    from the survey alone (no history, no statistics). Nameplate sums are
    upper bounds, so a reading above them is strong evidence for something
    not on the list (an EV) - and a reading near them for hours is
    implausible. `complete` is False if any row lacks a rating, in which
    case the sums are under-counts and nothing should be enforced on them."""
    ac = eq_rows[eq_rows.type == "ac"]
    cook = eq_rows[eq_rows.type.isin(COOKTOP_TYPES)]
    other = eq_rows[~eq_rows.type.isin(("ac",) + COOKTOP_TYPES)]
    ac_total = float(ac.running_kw.dropna().sum()) if not ac.empty else 0.0
    ac_units = int(ac.qty.fillna(1).sum()) if not ac.empty else 0
    induction_max = float(cook.running_kw.dropna().sum()) if not cook.empty else 0.0
    other_max = float(other.running_kw.dropna().sum()) if not other.empty else 0.0
    return {
        "complete": bool(eq_rows.running_kw.notna().all()) and not eq_rows.empty,
        "non_ac_non_target_max_kw": round(other_max, 2),
        "ac_units": ac_units,
        "ac_unit_kw": round(ac_total / ac_units, 2) if ac_units else 0.0,
        "ac_total_kw": round(ac_total, 2),
        "induction_max_kw": round(induction_max, 2),
        "max_ac_plus_other_kw": round(ac_total + other_max, 2),
        "max_without_ev_kw": round(ac_total + other_max + induction_max, 2),
    }


def ev_required_mask(day_kw, budget, window_slots):
    """Per slot: True if the actual reading exceeds everything the declared
    equipment could draw at once (AC + ordinary equipment, plus the cooktop
    when this slot is inside a survey window) - so it needs an EV, or is a
    data error."""
    mask = []
    for i, kw in enumerate(day_kw):
        cap = budget["max_ac_plus_other_kw"]
        if window_slots and i in window_slots:
            cap = budget["max_without_ev_kw"]
        mask.append(bool(budget["complete"] and cap > 0 and kw > cap * BUDGET_TOL))
    return mask


def build_day_card(scno, date, day_kw, eq_rows, typical_kw=None, recent_profile=None, sanctioned_kw=None,
                    ev_history=None, induction_history=None, detector_reliable=None, boundary_context=None):
    """day_kw: 48-length array of actual kW for this consumer on this day.
    typical_kw: optional 48-length array, this household's own median
    actual kW at each time-of-day across ALL their OTHER observed days -
    a stable, long-run baseline that already reflects this household's
    normal blend of fridge/ac/etc at each hour.
    recent_profile: optional (band_df, n_recent_days) from
    loader.build_recent_profile - a trailing 14-day low/median/high band
    per slot, plus how many of those days had data.
    sanctioned_kw: this consumer's sanctioned load (context only now -
    there's no longer a full per-slot attribution total to check it
    against, since the model only reports induction/ev).
    ev_history / induction_history: optional dicts, same shape as
    feature_cards.build_card's ev_candidate/induction_candidate - the REAL
    multi-day evidence (statistically calibrated across this consumer's
    whole ~100-day history in episodes.py) for whether today's reading is
    a recurring pattern or a new one.
    detector_reliable: whether episodes.py's own significance calibration
    trusts this consumer's day-to-day signal.
    boundary_context: optional (prev_tail, next_head) from
    build_boundary_context() - raw actual kW just before this day started
    and just after it ended, so a session crossing midnight isn't
    re-diagnosed from scratch on each side of the boundary."""
    equipment_list = []
    for _, r in eq_rows.iterrows():
        # running_kw in the equipment sheet is ALREADY the total for this
        # row (qty included, e.g. qty=3 ac at 2.5kW each -> running_kw=7.5).
        # Naming it "running_kw_total" here (not "kw_each") and never
        # re-multiplying by qty is deliberate.
        item = {"type": r.type, "qty": int(r.qty) if pd.notna(r.qty) else 1,
                 "running_kw_total": round(float(r.running_kw), 2) if pd.notna(r.running_kw) else None}
        if str(r.get("cycling", "")).lower() == "yes":
            item["cycling"] = True
        if str(r.get("always_on", "")).lower() == "yes":
            item["always_on"] = True
        windows = [r.get(f"window_{i}") for i in (1, 2, 3)]
        windows = [w for w in windows if isinstance(w, str) and w not in ("", "unknown") and "-" in w]
        if windows:
            item["survey_confirmed_windows"] = windows
        sessions = r.get("sessions_per_day")
        if pd.notna(sessions):
            item["sessions_per_day"] = float(sessions)
        equipment_list.append(item)

    times = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)]
    band, n_recent_days = recent_profile if recent_profile is not None else (None, None)
    readings = []
    window_slots = _parse_windows_to_slots(eq_rows)
    for i, (t, k) in enumerate(zip(times, day_kw)):
        r = {"time": t, "kw": round(float(k), 3)}
        # Window membership is worked out HERE, not left to the model: a 4B
        # model compared a time against three ranges wrongly (called eight
        # slots inside 11:00-15:00 "outside"). Absent = no confirmed window.
        if window_slots is not None:
            r["in_cooking_window"] = i in window_slots
        # Same reason for the EV windows: computed here, given as a fact.
        r["in_ev_window"] = _in_ev_window(i)
        if typical_kw is not None and not np.isnan(typical_kw[i]):
            r["typical_kw_this_slot"] = round(float(typical_kw[i]), 3)
        if band is not None and pd.notna(band.loc[i, "median"]):
            r["recent_14d_low"] = round(float(band.loc[i, "low"]), 3)
            r["recent_14d_high"] = round(float(band.loc[i, "high"]), 3)
            r["recent_14d_n_days"] = int(band.loc[i, "n_days"])
        readings.append(r)
    card = {"consumer_id": scno, "date": str(date), "equipment": equipment_list, "readings": readings}
    if n_recent_days is not None:
        card["recent_window_days_available"] = n_recent_days
    if sanctioned_kw is not None:
        card["sanctioned_kw"] = float(sanctioned_kw)
    # The model no longer weighs this household's history (trend) in its
    # decisions - only the adjacent-day readings, at the day's edges - so
    # the history blocks aren't sent (saves tokens, removes the temptation).
    # Code-side checks still receive them separately.
    if INCLUDE_HISTORY_IN_CARD:
        if ev_history is not None:
            card["ev_history"] = ev_history
        if induction_history is not None:
            card["induction_history"] = induction_history
        if detector_reliable is not None:
            card["detector_reliable"] = bool(detector_reliable)
    budget = compute_power_budget(eq_rows)
    pb = {k: v for k, v in budget.items() if k != "complete"}
    if budget["complete"]:
        mask = ev_required_mask([float(k) for k in day_kw], budget, _parse_windows_to_slots(eq_rows))
        pb["times_above_max_without_ev"] = [t for t, m in zip(times, mask) if m]
    else:
        pb["note"] = "some equipment ratings are missing, so these maxima are under-counts"
    pb["ordinary_floor_kw"] = round(float(np.min(day_kw)), 3)
    card["power_budget"] = pb
    if boundary_context is not None:
        prev_tail, next_head = boundary_context
        if prev_tail:
            card["prev_day_tail_kw"] = prev_tail
        if next_head:
            card["next_day_head_kw"] = next_head
    return card


def build_typical_profile(scales, scno):
    """Pull this consumer's hour-wise typical-load profile straight from
    loader.py's scales (already computed once, robustly, for every
    consumer in build_residuals() - no need to recompute it per call)."""
    return scales.loc[scno].to_numpy(dtype=float)


def flag_ceilings(slots, induction_ceiling, day_kw, sanctioned_kw=None, ev_history=None, tol=0.2):
    """Physical sanity checks, flagged not corrected:
      1. induction.attributed_kw can't exceed that equipment's own
         running_kw_total (induction_ceiling - None if this household
         has no surveyed cooktop, in which case induction should never
         be active at all).
      2. ev.attributed_kw can't exceed the soft EV-charger-class ceiling
         - EXCEPT this consumer's own confirmed ev_history.strongest_kw
         overrides the generic reference-class ceiling when it's higher
         (a real, already-confirmed episode shouldn't get flagged as
         implausible just because it happens to exceed a generic
         4-wheeler-fast reference range).
      3. Neither can exceed the slot's own actual kw.
      4. If sanctioned_kw is given, induction+ev together shouldn't
         require more than the sanctioned load."""
    ev_ceiling = EV_SOFT_CEILING_KW
    strongest = (ev_history or {}).get("strongest_kw")
    if strongest:
        ev_ceiling = max(ev_ceiling, strongest * 1.1)
    for i, s in enumerate(slots):
        kw = day_kw[i]
        ind, ev = s["induction"], s["ev"]
        if ind["active"]:
            if induction_ceiling is None:
                s.setdefault("flags", []).append(
                    "CEILING FLAG: induction active but this household has no surveyed cooktop")
            elif ind["attributed_kw"] > induction_ceiling + tol:
                s.setdefault("flags", []).append(
                    f"CEILING FLAG: induction attributed_kw={ind['attributed_kw']:.2f} exceeds "
                    f"its own running_kw_total ({induction_ceiling:.2f}kW)")
            if ind["attributed_kw"] > kw + tol:
                s.setdefault("flags", []).append(
                    f"CEILING FLAG: induction attributed_kw={ind['attributed_kw']:.2f} exceeds "
                    f"the slot's own actual reading (kw={kw:.2f})")
        if ev["active"]:
            if ev["attributed_kw"] > ev_ceiling + tol:
                s.setdefault("flags", []).append(
                    f"CEILING FLAG: ev attributed_kw={ev['attributed_kw']:.2f} exceeds the "
                    f"largest plausible ceiling for this household (~{ev_ceiling:.2f}kW)")
            if ev["attributed_kw"] > kw + tol:
                s.setdefault("flags", []).append(
                    f"CEILING FLAG: ev attributed_kw={ev['attributed_kw']:.2f} exceeds the "
                    f"slot's own actual reading (kw={kw:.2f})")
        ac = s.get("ac", {})
        ac_attr = ac["attributed_kw"] if ac.get("active") else 0
        total = (ind["attributed_kw"] if ind["active"] else 0) + (ev["attributed_kw"] if ev["active"] else 0) + ac_attr
        if total > kw * 1.05 + tol:
            s.setdefault("flags", []).append(
                f"ATTRIBUTION FLAG: induction+ev+ac attributed {total:.2f}kW together, more than the "
                f"slot's own actual reading (kw={kw:.2f})")
        if sanctioned_kw is not None and total > sanctioned_kw + tol:
            s.setdefault("flags", []).append(
                f"CEILING FLAG: induction+ev+ac ({total:.2f}kW) exceeds sanctioned load ({sanctioned_kw:.2f}kW)")
    return slots


def _runs(active_flags):
    """Yield (start, end_inclusive) for each contiguous True run."""
    n = len(active_flags)
    i = 0
    while i < n:
        if not active_flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and active_flags[j + 1]:
            j += 1
        yield i, j
        i = j + 1


def flag_ev_duration(slots):
    """An 'ev' run shorter than EV_MIN_DURATION_SLOTS is flagged, not
    deleted - the call might still be right (a real session cut short by
    the day boundary, see build_boundary_context). A run touching either
    boundary is NEVER flagged - its true length is unknown without the
    adjacent day's data."""
    n = len(slots)
    flags = [s["ev"]["active"] for s in slots]
    for i, j in _runs(flags):
        run_len = j - i + 1
        touches_boundary = (i == 0) or (j == n - 1)
        if not touches_boundary and run_len < EV_MIN_DURATION_SLOTS:
            for k in range(i, j + 1):
                slots[k].setdefault("flags", []).append(
                    f"DURATION FLAG: ev ran {run_len} slot(s), below the "
                    f"{EV_MIN_DURATION_SLOTS}-slot minimum for a real charging session")
    return slots


def _parse_windows_to_slots(eq_rows, cooktop_types=("induction_stove", "microwave_oven", "cooktop_other")):
    """Parse this consumer's survey_confirmed_windows (e.g. "11:00-15:00")
    into a set of slot indices (0-47) covered by ANY cooktop window.
    Returns None if there are no windows at all (nothing to check against)."""
    rows = eq_rows[eq_rows.type.isin(cooktop_types)]
    slot_set = set()
    found_any = False
    for _, r in rows.iterrows():
        for i in (1, 2, 3):
            w = r.get(f"window_{i}")
            if not isinstance(w, str) or w in ("", "unknown") or "-" not in w:
                continue
            found_any = True
            start, end = w.split("-")
            sh, sm = map(int, start.split(":"))
            eh, em = map(int, end.split(":"))
            start_slot, end_slot = sh * 2 + sm // 30, eh * 2 + em // 30
            slot_set.update(range(start_slot, end_slot))
    return slot_set if found_any else None


def reclassify_induction_as_ev(slots, day_kw, ev_history=None, min_slots=None, typical_kw=None, window_slots=None):
    """The ONE deliberate exception to 'flag, never silently correct' in
    this file, alongside fix_zero_attribution_gap earlier - and for the
    same reason: this isn't choosing between several plausible stories,
    it's applying the SAME duration+magnitude criteria step 4 already
    gives the model for ev, computed directly instead of hoping the model
    holds it consistently across a whole run.

    Tested across three separate rounds of prompt changes: a long,
    EV-shaped run overlapping a cooktop window got mislabeled induction
    every time under one prompt version, then swung to under-crediting
    EVERYTHING (not just EV-shaped runs) under the next. Two opposite
    failure modes from wording changes alone, never landing on a stable
    middle ground - a strong sign this specific judgement (a cumulative,
    48-slot-long override of a locally simpler default) isn't reliably
    within reach for a model this size. Rather than keep trading one
    failure mode for another through more prompt tuning, this reclassifies
    a run directly, in code, using the exact criteria that already caught
    every real case correctly when it only flagged instead of acting: a
    run of at least EV_MIN_DURATION_SLOTS marked induction, at an actual
    average magnitude in EV-charger-class range (or close to this
    household's own confirmed ev_history strongest_kw). The original
    induction call is recorded in the slot's flags, never silently
    dropped - this is a correction, not a cover-up.

    Magnitude is judged on EXCESS over typical_kw when available, not raw
    day_kw - a household with a high, noisy baseline (several kW of
    ordinary AC/fan/lighting load even with nothing unusual happening)
    can show raw kw in EV-charger range purely from baseline, while the
    actual COOKING contribution sits well under the induction ceiling.
    Checking raw kw against such a household mistook a real ~2-hour
    evening meal session for EV, precisely because its baseline that
    evening was already elevated. Falls back to raw day_kw when
    typical_kw isn't passed, since some callers won't have it."""
    min_slots = min_slots or EV_MIN_DURATION_SLOTS
    # A slot where ev is ALREADY active is a pair (induction + ev) the model
    # chose on purpose - there is nothing to reclassify, and stripping the
    # induction would undo the lean toward induction inside a cooking window.
    flags = [s["induction"]["active"] and not s["ev"]["active"] for s in slots]
    strongest = (ev_history or {}).get("strongest_kw")
    ev_ceiling = EV_SOFT_CEILING_KW
    if strongest:
        ev_ceiling = max(ev_ceiling, strongest * 1.1)
    magnitudes = ([max(0.0, k - t) for k, t in zip(day_kw, typical_kw)] if typical_kw is not None
                  else list(day_kw))
    for i, j in _runs(flags):
        run_len = j - i + 1
        if run_len < min_slots:
            continue
        avg_kw = sum(magnitudes[i:j + 1]) / run_len
        looks_like_ev = 3.0 <= avg_kw or (strongest is not None and avg_kw >= strongest * 0.7)
        if not looks_like_ev:
            continue
        for k in range(i, j + 1):
            s = slots[k]
            old_att = s["induction"].get("attributed_kw", 0.0)
            if window_slots is not None and k in window_slots:
                # Inside a cooking window induction has priority and appliances
                # stack: the size of the run needs an ev, but the induction call
                # is KEPT and ev takes what is left of the reading.
                att = round(min(max(day_kw[k] - old_att, 0.0), ev_ceiling, day_kw[k]), 3)
                s["ev"] = {"active": True, "confidence": 0.7, "attributed_kw": att, "trend": "within_day"}
                s.setdefault("flags", []).append(
                    f"AUTO-RECLASSIFIED: a {run_len}-slot run averaging {avg_kw:.2f}kW is too large and long "
                    f"for induction alone - ev added, and because this slot is inside a cooking window the "
                    f"induction call (attributed_kw={old_att:.2f}) was KEPT (stacked)")
                continue
            att = round(min(day_kw[k], ev_ceiling), 3)
            s["induction"] = {"active": False, "confidence": 0.1, "attributed_kw": 0.0,
                               "trend": "insufficient_history"}
            s["ev"] = {"active": True, "confidence": 0.7, "attributed_kw": att, "trend": "within_day"}
            s.setdefault("flags", []).append(
                f"AUTO-RECLASSIFIED: model labeled induction (attributed_kw={old_att:.2f}) for this "
                f"slot, part of a {run_len}-slot run averaging {avg_kw:.2f}kW actual - reclassified "
                "to ev based on duration+magnitude criteria (step 4)")
    return slots


def flag_induction_duration(slots, window_slots=None):
    """Two checks for induction staying active too long:
      1. (stronger signal) if window_slots is given (this consumer's
         actual survey_confirmed_windows, parsed to slot indices - see
         _parse_windows_to_slots), flag any active slot that falls
         OUTSIDE every cooktop window. A multi-dish meal legitimately
         runs long WITHIN a window; it should not extend past it.
      2. (softer signal, fallback) a run staying active for MORE than
         INDUCTION_MAX_DURATION_SLOTS is flagged regardless of windows -
         even a very elaborate meal has some limit. Boundary-touching
         runs are skipped for the same reason as flag_ev_duration -
         unknown true length."""
    n = len(slots)
    if window_slots is not None:
        for i, s in enumerate(slots):
            if s["induction"]["active"] and i not in window_slots:
                s.setdefault("flags", []).append(
                    f"WINDOW FLAG: induction active at slot {i} ({s['time']}), outside every "
                    "survey_confirmed_windows range for this household's cooktop")
    flags = [s["induction"]["active"] for s in slots]
    for i, j in _runs(flags):
        run_len = j - i + 1
        touches_boundary = (i == 0) or (j == n - 1)
        if not touches_boundary and run_len > INDUCTION_MAX_DURATION_SLOTS:
            for k in range(i, j + 1):
                slots[k].setdefault("flags", []).append(
                    f"DURATION FLAG: induction stayed active for {run_len} consecutive slots "
                    f"(above the ~{INDUCTION_MAX_DURATION_SLOTS}-slot expectation even for an "
                    "elaborate meal) - likely something else overlapping the window")
    return slots


def flag_boundary_continuity_mismatch(slots, boundary_context, typical_kw=None, tol_ratio=1.3):
    """Checks the model's own reasoning against the boundary evidence it was
    given, rather than trusting that citing prev_day_tail_kw meant it drew
    the right conclusion from it. Seen in testing: the model's reasoning
    explicitly says a reading "continues steady" from prev_day_tail_kw (a
    confirmed EV session the night before), then concludes "neither active"
    anyway - it read the evidence and drew the opposite conclusion the
    prompt asks for. This flags any slot in the first few of the day where
    the actual kw is within tol_ratio of the last prev_day_tail_kw reading,
    but ev.active is False - a strong sign of exactly this failure, whether
    or not the reasoning text happens to mention prev_day_tail_kw.
    "Elevated" is judged relative to THIS household's own typical at that
    slot, not a fixed kW floor - an earlier version used a flat 1.0kW
    threshold, which was fine for a household with a ~0.3kW baseline but
    produced false positives for one whose ordinary baseline already sits
    near 1kW (an unremarkable reading for them looked "elevated" only by
    the fixed-number standard, not relative to what's actually normal for
    that specific household)."""
    if boundary_context is None:
        return slots
    prev_tail, _ = boundary_context
    if not prev_tail:
        return slots
    last_prev_kw = prev_tail[-1]["kw"]
    last_prev_typ = typical_kw[-1] if typical_kw is not None else None
    baseline_floor = max(1.0, (last_prev_typ or 0) * 2) if last_prev_typ is not None else 1.0
    if last_prev_kw < baseline_floor:
        return slots  # not meaningfully elevated for THIS household - nothing to continue from
    for i, s in enumerate(slots[:len(prev_tail)]):
        kw = s.get("actual_kw")
        if kw is None:
            continue
        if kw >= last_prev_kw / tol_ratio and not s["ev"]["active"] and not s["ac"]["active"]:
            s.setdefault("flags", []).append(
                f"CONTINUITY FLAG: kw={kw:.2f} at this slot is close to the previous day's "
                f"final reading ({last_prev_kw:.2f}kW) but ev is not marked active here - check "
                "whether this is the same session mislabeled across the midnight boundary")
    return slots


import re as _re

# Natural-language claims about window membership. The check used to look
# for a few exact phrasings and missed "Outside induction window", so a
# model that called eight slots inside 11:00-15:00 "outside" was never
# flagged. These patterns match how the claim is actually worded.
_OUTSIDE_WINDOW_RE = _re.compile(
    r"\boutside\b[^.;]{0,40}window"
    r"|\bno\s+(?:cooking\s+|cooktop\s+|induction\s+|survey\s+|meal\s+)?window"
    r"|\bnot\s+(?:in|inside|within)\s+(?:a\s+|the\s+|any\s+)?(?:cooking\s+|cooktop\s+|induction\s+|survey\s+)?window"
    r"|\boutside\s+(?:the\s+)?\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}", _re.I)
_INSIDE_WINDOW_RE = _re.compile(
    r"\b(?:inside|within)\b[^.;]{0,40}window"
    r"|\b(?:inside|within)\s+(?:the\s+)?\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}"
    r"|window[^.;]{0,25}\bactive\b"
    r"|\bin\s+(?:the\s+|a\s+)?(?:cooking\s+|cooktop\s+|induction\s+|survey\s+)?window\b", _re.I)


def flag_reasoning_window_mismatch(slots, window_slots):
    """Cross-checks a claim buried in free text against the real, computed
    window membership. Nothing structured carries this claim, so no other
    guardrail can see it. Flags only - the reading and the marks are left as
    they are."""
    if window_slots is None:
        return slots
    for i, s in enumerate(slots):
        text = s.get("reasoning", "")
        in_window = i in window_slots
        claims_outside = bool(_OUTSIDE_WINDOW_RE.search(text))
        claims_inside = (not claims_outside) and bool(_INSIDE_WINDOW_RE.search(text))
        if in_window and claims_outside:
            s.setdefault("flags", []).append(
                "REASONING FLAG: the text says this slot is outside every cooktop window, but it IS "
                "inside one (in_cooking_window=true) - the window was misjudged")
        elif (not in_window) and claims_inside:
            s.setdefault("flags", []).append(
                "REASONING FLAG: the text says this slot is inside a cooktop window, but it is NOT "
                "(in_cooking_window=false) - the window was misjudged")
    return slots


_INDUCTION_HEDGE_PHRASES = ("or induction", "induction or", "+ induction", "and induction",
                            "maybe induction", "possibly induction", "could be induction",
                            "likely induction", "induction start", "induction possible",
                            "or microwave", "microwave or", "+ microwave", "and microwave",
                            "maybe microwave", "possibly microwave", "could be microwave",
                            "likely microwave", "microwave start", "microwave possible",
                            "or cooktop", "cooktop or", "+ cooktop", "and cooktop")

def flag_induction_hedge(slots, window_slots):
    """Catches the model naming induction as a real possibility IN ITS OWN
    REASONING TEXT, then not committing to it in the structured field -
    seen repeatedly in testing even after three rounds of prompt changes
    asking it not to hedge (e.g. "AC + induction or AC alone" followed by
    induction.active=false). Rather than keep betting on prompt wording
    to fix this, this flags it directly: if a slot is inside a cooktop
    window and the reasoning text names induction as a plausible
    explanation but induction.active is False, that's surfaced for
    review - never auto-corrected, since the model may have good reason
    to rule it out that just wasn't captured by this simple phrase
    match, but this pattern has been common enough that it needs a human
    look every time, not silent trust."""
    if window_slots is None:
        return slots
    for i, s in enumerate(slots):
        if i not in window_slots or s["induction"]["active"]:
            continue
        text = s.get("reasoning", "").lower()
        if any(p in text for p in _INDUCTION_HEDGE_PHRASES):
            s.setdefault("flags", []).append(
                "HEDGE FLAG: reasoning names induction as plausible in this in-window slot, but "
                "induction.active is False - the model may be hedging instead of committing; "
                "review whether induction should have been credited here")
    return slots


_AC_CLAIM_PHRASES = ("fits ac", "ac cycling", "ac alone", "ac explains", "plausibly ac")

def flag_implausible_ac_claim(slots, day_kw, eq_rows, typical_kw=None):
    """A specific, checkable physical claim: "this is AC". Seen on real
    data: "excess fits AC cycling" repeated across dozens of slots, several
    above the most AC PLUS every other ordinary appliance could ever draw
    at once - an arithmetic impossibility stated as fact, the same
    degenerate-repetition failure noted when prompts grew long. Checks BOTH
    the free-text claim and the structured ac block against the household's
    own declared equipment (power budget), not against its history."""
    budget = compute_power_budget(eq_rows)
    if not budget["complete"] or budget["ac_total_kw"] <= 0:
        return slots
    cap = budget["max_ac_plus_other_kw"]
    for i, s in enumerate(slots):
        text = s.get("reasoning", "").lower()
        claims_ac = any(p in text for p in _AC_CLAIM_PHRASES) or bool(s.get("ac", {}).get("active"))
        kw = day_kw[i]
        if claims_ac and kw > cap * BUDGET_TOL:
            s.setdefault("flags", []).append(
                f"IMPLAUSIBLE AC CLAIM: this is attributed to AC, but actual kw={kw:.2f} exceeds "
                f"the ac ceiling ({budget['ac_total_kw']:.2f}kW) plus every other declared "
                f"appliance combined ({cap:.2f}kW total) - AC cannot explain it as stated, review this slot")
    return slots


def flag_unattributed_excess(slots, day_kw, typical_kw, min_count=6, ratio=3.0):
    """DAY-LEVEL check (not per-slot): counts slots where the actual
    reading is far above typical (>=ratio x) but NEITHER induction nor ev
    was marked active. A few such slots is normal (small ordinary loads
    the model correctly declined to over-interpret) - this only fires when
    it's a large share of the day, which is the sign of a real, sustained,
    unexplained load the reasoning is silently waving off rather than
    flagging. This is a deliberately narrow replacement for the old
    full-energy-balance PLAUSIBILITY FLAG: it doesn't try to attribute
    anything or track a running total, it just says "a lot of this day
    looks unusual and nothing was ever marked active - a person should
    look at this day.\""""
    if typical_kw is None:
        return None
    count = 0
    for i, s in enumerate(slots):
        kw, typ = day_kw[i], typical_kw[i]
        if typ is None or np.isnan(typ) or typ <= 0:
            continue
        if (kw >= ratio * typ and kw > 1.0 and not s["induction"]["active"] and not s["ev"]["active"]
                and not s.get("ac", {}).get("active")):
            count += 1
    if count >= min_count:
        return (f"DAY-LEVEL FLAG: {count} of {len(slots)} slots are {ratio:.0f}x or more above "
                "typical with none of induction, ev or ac marked active - a substantial, sustained "
                "unexplained load this day that the reasoning never flagged; review by hand")
    return None


def _ensure_ac(slots):
    """Older results (and hand-written ones) have no ac block - give them an
    inactive one so every check can rely on it existing."""
    for s in slots:
        s.setdefault("ac", {"active": False, "confidence": 0.0, "attributed_kw": 0.0, "units_running": 0})
    return slots


def _stitched_len(i, j, n, day_kw, boundary_context):
    """Length of the run i..j, plus the steady level continuing on the other
    side of midnight when the run touches the start or end of the day - so a
    charge that began yesterday evening isn't judged as if it started at 00:00."""
    length = j - i + 1
    prev_tail, next_head = boundary_context or (None, None)
    if i == 0 and prev_tail:
        near = [r["kw"] for r in reversed(prev_tail)]
        if _close(day_kw[0], near[0]):
            length += _plateau_len(near)
    if j == n - 1 and next_head:
        near = [r["kw"] for r in next_head]
        if _close(day_kw[-1], near[0]):
            length += _plateau_len(near)
    return length


def flag_ac_calls(slots, budget):
    """Structural checks on the ac block (flag, never correct):
      - can't be active with no AC surveyed, or with 0 units;
      - units_running can't exceed the units the household owns;
      - attributed_kw can't exceed the ac ceiling or what that many units draw;
      - AC usually runs an hour or more, so a single isolated active slot is
        flagged as a lean (not a veto): more likely cooking or noise."""
    n = len(slots)
    ac_units, ac_total, unit_kw = budget["ac_units"], budget["ac_total_kw"], budget["ac_unit_kw"]
    for s in slots:
        ac = s["ac"]
        if not ac["active"]:
            continue
        if ac_units == 0:
            s.setdefault("flags", []).append("AC FLAG: ac marked active but no AC was surveyed for this household")
            continue
        if ac["units_running"] == 0:
            s.setdefault("flags", []).append("AC FLAG: ac marked active with units_running=0")
        if ac["units_running"] > ac_units:
            s.setdefault("flags", []).append(
                f"AC FLAG: units_running={ac['units_running']} but this household only has {ac_units} AC unit(s)")
        if ac["attributed_kw"] > ac_total + 0.2:
            s.setdefault("flags", []).append(
                f"AC FLAG: ac attributed_kw={ac['attributed_kw']:.2f} exceeds the AC ceiling ({ac_total:.2f}kW)")
        elif ac["units_running"] > 0 and unit_kw and ac["attributed_kw"] > ac["units_running"] * unit_kw * 1.25 + 0.2:
            s.setdefault("flags", []).append(
                f"AC FLAG: ac attributed_kw={ac['attributed_kw']:.2f} is more than {ac['units_running']} "
                f"unit(s) at ~{unit_kw:.2f}kW each could draw")
    for i, j in _runs([s["ac"]["active"] for s in slots]):
        if j - i + 1 == 1 and i != 0 and j != n - 1:
            slots[i].setdefault("flags", []).append(
                "AC LEAN FLAG: ac active for a single isolated slot; AC usually runs an hour or more "
                "(2+ slots), so this is more likely cooking or noise - check")
    return slots


def enforce_boundary_continuity(slots, day_kw, budget, boundary_context, ev_history=None, prev_last_ev=None):
    """A charge that straddles midnight is ONE session. If the level just across
    the day boundary is charger-shaped (a labelled EV yesterday, or a flat plateau
    well above ordinary equipment + one AC unit), the slots on this side that keep
    following that level are EV, and any AC call there is replaced. Deterministic:
    the model can't flip the label because the date changed.

    Third deliberate exception to 'flag, never silently correct' (after
    reclassify_induction_as_ev and enforce_ev_when_required) - it is applying a
    rule the prompt already states (step 5), computed directly because the model
    was seen ignoring it. Every marked slot says so in its flags.

    prev_last_ev: whether yesterday's own LAST slot was labelled EV - the strong
    signal, available when days are run in order. When it's None the plateau-shape
    test (long enough, and above ordinary equipment + one AC unit) is the fallback."""
    if not boundary_context:
        return slots
    prev_tail, next_head = boundary_context
    n = len(slots)
    floor = float(np.min(day_kw))
    charger_floor = FLAT_PLATEAU_MARGIN * (budget["non_ac_non_target_max_kw"] + budget["ac_unit_kw"])
    strongest = (ev_history or {}).get("strongest_kw")
    ev_ceiling = max(EV_SOFT_CEILING_KW, strongest * 1.1) if strongest else EV_SOFT_CEILING_KW

    def follow(level, idxs, source_len, labelled_ev, side):
        if level - floor < MIN_DRAW_KW["ev"]:
            return
        if not labelled_ev and not (source_len >= EV_MIN_DURATION_SLOTS and
                                    (not budget["complete"] or level >= charger_floor)):
            return
        run = []
        for k in idxs:
            if day_kw[k] >= CONTINUITY_FLOOR_FRAC * level and day_kw[k] - floor >= MIN_DRAW_KW["ev"]:
                run.append(k)
            else:
                break
        if not run or source_len + len(run) < EV_MIN_DURATION_SLOTS:
            return
        for k in run:
            s = slots[k]
            was_ac = s["ac"]["active"]
            ind_a = s["induction"]["attributed_kw"] if s["induction"]["active"] else 0.0
            att = round(min(max(day_kw[k] - ind_a, 0.0), ev_ceiling, day_kw[k]), 3)
            s["ev"] = {"active": True, "confidence": 0.75, "attributed_kw": att, "trend": "within_day"}
            s["ac"] = {"active": False, "confidence": 0.0, "attributed_kw": 0.0, "units_running": 0}
            s.setdefault("flags", []).append(
                f"CONTINUITY-MARKED EV: kw={day_kw[k]:.2f} continues the {level:.2f}kW level {side} the "
                f"midnight boundary ({source_len} slot(s) there + {len(run)} here)"
                + ("; the model's AC call was replaced - a session doesn't become AC because the date changed"
                   if was_ac else ""))

    if prev_tail:
        near = [r["kw"] for r in reversed(prev_tail)]          # nearest-the-boundary first
        follow(near[0], range(n), _plateau_len(near), bool(prev_last_ev), "before")
    if next_head:
        heads = [r["kw"] for r in next_head]
        follow(heads[0], range(n - 1, -1, -1), _plateau_len(heads), False, "after")
    return slots


def apply_ev_timing_lean(slots, ev_history=None):
    """Assumed timing, applied as a LEAN, never a gate: an EV run that STARTS
    mid-day (not from 17:00, not overnight, not near this household's own
    median start) keeps its label but loses confidence. A run carried in from
    the previous day is exempt - it started in the preferred window yesterday.
    Arithmetic/continuity-marked EVs are exempt too. Must run AFTER
    derive_trends so carried_in is already set."""
    med = (ev_history or {}).get("median_start_hr")
    for i, j in _runs([s["ev"]["active"] for s in slots]):
        if i == 0 or slots[i]["ev"].get("trend") in ("carried_in", "carried_both"):
            continue
        if any("BUDGET-MARKED" in f or "CONTINUITY-MARKED" in f
               for k in range(i, j + 1) for f in slots[k].get("flags", [])):
            continue
        start = i / 2.0
        near_own = med is not None and min(abs(start - med), 24 - abs(start - med)) <= EV_LEAN_WINDOW_H
        if start >= EV_LEAN_START_HR or start < 6 or near_own:
            continue
        for k in range(i, j + 1):
            slots[k]["ev"]["confidence"] = round(slots[k]["ev"]["confidence"] * EV_LEAN_CONF_MULT, 2)
        slots[i].setdefault("flags", []).append(
            f"TIMING LEAN: ev run starts {slots[i]['time']}, before the usual evening/night start"
            + (f" (this household's median start ~{med:.0f}:00)" if med is not None else "")
            + " - confidence lowered, label kept")
    return slots


def enforce_ev_when_required(slots, day_kw, budget, window_slots, sanctioned_kw=None,
                             boundary_context=None, ev_history=None, auto_mark=AUTO_MARK_EV_WHEN_REQUIRED):
    """The second deliberate exception to 'flag, never silently correct'
    (the first is reclassify_induction_as_ev), for the same reason: it is
    arithmetic, not judgment. If a reading exceeds everything this
    household's DECLARED equipment could draw at once, the surplus is not
    AC and not ordinary equipment - it needs an EV (or is a data error).
    A sustained plateau (>= NEAR_MAX_FRAC of that maximum) containing at
    least one such slot, and reaching EV_MIN_DURATION_SLOTS (counting a
    steady level continuing across midnight), is marked ev; a shorter run
    is only flagged, since the 4-slot minimum stands. Readings above the sanctioned load are
    treated as data errors, never as evidence. Every marked slot says so in
    its flags, so nothing is silent."""
    if not budget["complete"] or budget["max_ac_plus_other_kw"] <= 0:
        return slots
    n = len(slots)
    required = ev_required_mask(day_kw, budget, window_slots)
    if sanctioned_kw:
        for i, kw in enumerate(day_kw):
            if required[i] and kw > sanctioned_kw * 1.02:
                required[i] = False
                slots[i].setdefault("flags", []).append(
                    f"DATA FLAG: kw={kw:.2f} exceeds the sanctioned load ({sanctioned_kw:.2f}kW) - more "
                    "than the connection can deliver, so likely a meter/data error, not evidence of any appliance")
    ev_ceiling = EV_SOFT_CEILING_KW
    strongest = (ev_history or {}).get("strongest_kw")
    if strongest:
        ev_ceiling = max(ev_ceiling, strongest * 1.1)

    def cap_at(k):
        return budget["max_without_ev_kw"] if (window_slots and k in window_slots) else budget["max_ac_plus_other_kw"]

    # A plateau is a run that stays at NEAR_MAX_FRAC or more of the most AC +
    # ordinary equipment could draw. If ANY slot in it is strictly above the
    # budget, the whole plateau is the same event (a run of readings that
    # stays that high for hours around an impossible one is not a different
    # appliance). Plateaus with no impossible slot are only flagged, below,
    # by flag_sustained_near_max.
    near = [kw >= NEAR_MAX_FRAC * budget["max_ac_plus_other_kw"] for kw in day_kw]
    for i, j in _runs(near):
        req = [k for k in range(i, j + 1) if required[k]]
        if not req:
            continue
        stitched = _stitched_len(i, j, n, day_kw, boundary_context)
        if stitched < EV_MIN_DURATION_SLOTS or not auto_mark:
            why = (f"the run is {stitched} slot(s), under the {EV_MIN_DURATION_SLOTS}-slot minimum, so it was not auto-marked"
                   if stitched < EV_MIN_DURATION_SLOTS else "auto-marking is off")
            for k in req:
                if not slots[k]["ev"]["active"]:
                    slots[k].setdefault("flags", []).append(
                        f"BUDGET FLAG: kw={day_kw[k]:.2f} is above the most this household's declared equipment "
                        f"could draw at once ({cap_at(k):.2f}kW), so an EV (or a data error) is required - {why}")
            continue
        floor = PLATEAU_EXTEND_FRAC * (sum(day_kw[i:j + 1]) / (j - i + 1))
        a, b = i, j
        while a - 1 >= 0 and day_kw[a - 1] >= floor:
            a -= 1
        while b + 1 < n and day_kw[b + 1] >= floor:
            b += 1
        for k in range(a, b + 1):
            if slots[k]["ev"]["active"]:
                continue
            ac_a = slots[k]["ac"]["attributed_kw"] if slots[k]["ac"]["active"] else 0.0
            ind_a = slots[k]["induction"]["attributed_kw"] if slots[k]["induction"]["active"] else 0.0
            residual = max(day_kw[k] - cap_at(k), 0.0)
            att = min(max(day_kw[k] - ac_a - ind_a, residual), ev_ceiling, day_kw[k])
            slots[k]["ev"] = {"active": True, "confidence": 0.7 if required[k] else 0.55,
                              "attributed_kw": round(att, 3), "trend": "within_day"}
            reason = (f"kw={day_kw[k]:.2f} is above the most declared equipment could draw at once ({cap_at(k):.2f}kW)"
                      if required[k] else
                      f"kw={day_kw[k]:.2f} is part of the same sustained plateau as the slot(s) above that maximum")
            slots[k].setdefault("flags", []).append(
                f"BUDGET-MARKED EV: {reason}; a {stitched}-slot run (counting a steady level across "
                "midnight) - marked ev in code")
    return slots


def flag_sustained_near_max(slots, day_kw, budget, boundary_context=None):
    """A softer sibling of the budget rule (flag only): a sustained reading
    at NEAR_MAX_FRAC or more of the most AC plus ordinary equipment could
    ever draw, for the EV minimum length or longer, with no ev marked. It
    stays under the hard ceiling, but would need nearly every AC unit and all
    other equipment running flat out for hours."""
    if not budget["complete"] or budget["max_ac_plus_other_kw"] <= 0:
        return slots
    cap = budget["max_ac_plus_other_kw"]
    n = len(slots)
    near = [kw >= NEAR_MAX_FRAC * cap for kw in day_kw]
    for i, j in _runs(near):
        stitched = _stitched_len(i, j, n, day_kw, boundary_context)
        if stitched < EV_MIN_DURATION_SLOTS:
            continue
        for k in range(i, j + 1):
            if not slots[k]["ev"]["active"]:
                slots[k].setdefault("flags", []).append(
                    f"SUSTAINED HIGH LOAD FLAG: kw={day_kw[k]:.2f} is at least {int(NEAR_MAX_FRAC * 100)}% of the "
                    f"most AC plus ordinary equipment could ever draw ({cap:.2f}kW), for {stitched} slots in a row "
                    "with no ev marked - that needs nearly every AC unit and all other equipment flat out for "
                    "hours; consider EV")
    return slots


def derive_trends(slots, day_kw, boundary_context):
    """The trend label now means only one thing: does this run carry over
    from the previous day / continue into the next? It is derived HERE from
    the adjacent-day readings (a run touching the day's edge, at the same
    level as the reading just across the boundary) rather than taken from
    the model, and it uses nothing about the middle of the day. If the model
    claimed a carry-over the readings don't support, that is flagged."""
    prev_tail, next_head = boundary_context or (None, None)
    n = len(slots)
    p_last = prev_tail[-1]["kw"] if prev_tail else None
    n_first = next_head[0]["kw"] if next_head else None
    for key in ("induction", "ev"):
        claimed = [s[key].get("trend") for s in slots]
        for s in slots:
            s[key]["trend"] = "within_day" if s[key]["active"] else "insufficient_history"
        for i, j in _runs([s[key]["active"] for s in slots]):
            cin = i == 0 and p_last is not None and _close(day_kw[0], p_last)
            cout = j == n - 1 and n_first is not None and _close(day_kw[-1], n_first)
            label = "carried_both" if (cin and cout) else "carried_in" if cin else "carried_out" if cout else "within_day"
            for k in range(i, j + 1):
                slots[k][key]["trend"] = label
            said = claimed[i]
            if said in ("carried_in", "carried_out", "carried_both") and said != label:
                slots[i].setdefault("flags", []).append(
                    f"TREND FLAG: {key} was labeled {said}, but the adjacent day's readings "
                    + ("do not show that level continuing across the boundary" if label == "within_day"
                       else f"indicate {label} instead"))
    return slots


def reconcile_attributions(slots, day_kw, budget):
    """Never attribute more than the meter read. induction + ev + ac together
    can't exceed the slot's actual kW - the meter is the whole of what was
    drawn. If they do, cut back in order: AC first (it needs positive evidence
    and is the one a small model over-claims, e.g. copying its 7.2kW ceiling
    into slots reading 2kW), then EV, then induction (the primary target, and
    already a slot-averaged share). Arithmetic, not judgment, so it is applied
    in code - but never silently: every trimmed slot says what was cut. An
    appliance cut to nothing is switched off; AC's units_running is brought
    back in line with what is left."""
    unit_kw, ac_units = budget["ac_unit_kw"], budget["ac_units"]
    for i, s in enumerate(slots):
        kw = float(day_kw[i])
        parts = {k: (s[k]["attributed_kw"] if s[k]["active"] else 0.0) for k in ("ac", "ev", "induction")}
        total = sum(parts.values())
        if total <= kw + 0.005:
            continue
        before, excess = dict(parts), total - kw
        for k in ("ac", "ev", "induction"):
            cut = min(parts[k], excess)
            parts[k] -= cut
            excess -= cut
            if excess <= 1e-9:
                break
        changes = []
        for k in ("ac", "ev", "induction"):
            if abs(parts[k] - before[k]) <= 1e-9:
                continue
            changes.append(f"{k} {before[k]:.2f}->{parts[k]:.2f}kW")
            if parts[k] <= 0.005:
                s[k]["active"], s[k]["attributed_kw"] = False, 0.0
                if k == "ac":
                    s[k]["units_running"] = 0
            else:
                s[k]["attributed_kw"] = round(parts[k], 3)
                if k == "ac" and unit_kw:
                    s[k]["units_running"] = max(1, min(ac_units, int(np.ceil(parts[k] / unit_kw - 1e-9))))
        s.setdefault("flags", []).append(
            f"ATTRIBUTION TRIMMED: induction+ev+ac were attributed {total:.2f}kW together but the meter "
            f"read {kw:.2f}kW - cut {', '.join(changes)} so the total never exceeds the reading")
    return slots


STACK_ROOM_MIN_KW = 0.3   # least unaccounted-for reading worth noting as room to stack induction


def flag_stacking(slots, day_kw, window_slots, budget):
    """Appliances stack, and none stops just because a cooking window opens.
    Two checks (flags only - the decision stays the model's):
      1. SWAP: induction starts in a window slot while an EV or AC that was
         running in the slot before is dropped, yet the reading has not
         fallen - the appliance was replaced instead of stacked.
      2. ROOM: inside a window, ev and/or ac are on, induction is not, and
         the reading has room left beyond what ev+ac already account for -
         induction could be stacked on top (ev+induction, induction+ac or
         all three). Once per run, and only when the room is worth a look
         (at least half the cooktop's rating)."""
    if not window_slots:
        return slots
    n = len(slots)
    for i in range(1, n):
        if i not in window_slots:
            continue
        cur, prev = slots[i], slots[i - 1]
        if cur["induction"]["active"] and not prev["induction"]["active"]:
            for key in ("ev", "ac"):
                if prev[key]["active"] and not cur[key]["active"] and day_kw[i] >= 0.75 * day_kw[i - 1]:
                    cur.setdefault("flags", []).append(
                        f"STACK FLAG: {key} was active at {prev['time']} and the reading is still at the same "
                        f"level ({day_kw[i]:.2f}kW vs {day_kw[i - 1]:.2f}kW) when induction starts at "
                        f"{cur['time']}, but {key} was dropped - appliances stack, and none stops because a "
                        "cooking window starts")
    room_min = max(STACK_ROOM_MIN_KW, 0.5 * budget["induction_max_kw"])
    mask = []
    for i, s in enumerate(slots):
        used = ((s["ev"]["attributed_kw"] if s["ev"]["active"] else 0.0)
                + (s["ac"]["attributed_kw"] if s["ac"]["active"] else 0.0))
        mask.append(i in window_slots and not s["induction"]["active"]
                    and (s["ev"]["active"] or s["ac"]["active"]) and day_kw[i] - used >= room_min)
    for i, j in _runs(mask):
        slots[i].setdefault("flags", []).append(
            f"STACK NOTE: {slots[i]['time']}-{slots[j]['time']} is inside a cooking window with ev/ac on and "
            f"at least {room_min:.1f}kW of the reading not accounted for - induction could be stacked on top "
            "(ev+induction, induction+ac, or all three) - check")
    return slots


def _used_by_ev_ac(s):
    return ((s["ev"]["attributed_kw"] if s["ev"]["active"] else 0.0)
            + (s["ac"]["attributed_kw"] if s["ac"]["active"] else 0.0))


def fill_induction_attribution(slots, day_kw, typical_kw, budget):
    """An induction call marked active with 0 kW is incoherent (seen on real
    output: five slots 'active' at confidence 1 with attributed_kw 0, so they
    contributed nothing to any total). Give it the share the reading supports:
    the excess over typical, at least a quarter of the cooktop's rating and at
    most its rating, and never more than the reading leaves after ev/ac.
    Filled numbers say so in the slot's flags."""
    rating = budget["induction_max_kw"]
    if rating <= 0:
        return slots
    for i, s in enumerate(slots):
        ind = s["induction"]
        if not ind["active"] or ind["attributed_kw"] >= 0.05:
            continue
        used = _used_by_ev_ac(s)
        excess = 0.0
        if typical_kw is not None and not np.isnan(typical_kw[i]):
            excess = max(float(day_kw[i]) - float(typical_kw[i]) - used, 0.0)
        est = min(rating, max(excess, 0.25 * rating), max(float(day_kw[i]) - used, 0.0))
        if est < 0.05:
            continue
        ind["attributed_kw"] = round(est, 3)
        s.setdefault("flags", []).append(
            f"ATTRIBUTION FILLED: induction was marked active with 0kW; estimated {est:.2f}kW from the "
            f"reading's excess over typical (at least a quarter of the {rating:.1f}kW rating), capped by "
            "what ev/ac leave of the reading")
    return slots


def credit_induction_in_windows(slots, day_kw, typical_kw, budget, window_slots,
                                auto=AUTO_CREDIT_INDUCTION_IN_WINDOWS):
    """PRIORITY RULE for induction, limited to what looks like cooking.
    Inside a cooking window, an elevation over this household's typical that a
    running ev/ac does not already account for is credited to induction FIRST
    (up to its rating), at low confidence, and says so in the flags. Seen on
    real output: the model wrote in-window elevations off as "background
    noise" and credited nothing - but crediting EVERY elevation matched a whole
    four-hour morning window to induction. So a candidate run must be
    cooking-shaped: its strongest slot at least INDUCTION_CREDIT_PEAK_FRAC of
    the cooktop's rating over typical (a burst, not a low flat rise), and at
    most INDUCTION_CREDIT_MAX_RUN slots (a meal, not a window) - a longer run
    keeps its strongest stretch. A single in-window slot that dips between two
    eligible slots is bridged so one meal isn't split into pieces that each
    fail the peak test.
    Additive: never takes anything from an ev/ac the model marked."""
    if not window_slots or typical_kw is None or budget["induction_max_kw"] <= 0:
        return slots
    rating = budget["induction_max_kw"]
    peak_needed = max(INDUCTION_CREDIT_MIN_KW, INDUCTION_CREDIT_PEAK_FRAC * rating)
    n = len(slots)
    left = {}
    for i, s in enumerate(slots):
        if i in window_slots and not s["induction"]["active"] and not np.isnan(typical_kw[i]):
            room = float(day_kw[i]) - float(typical_kw[i]) - _used_by_ev_ac(s)
            if room >= INDUCTION_CREDIT_MIN_KW:
                left[i] = room
    # Bridge single-slot dips (computed from the ORIGINAL eligible set, so a
    # bridge never chains into another bridge).
    eligible = set(left)
    for i in range(1, n - 1):
        if (i not in eligible and i in window_slots and not slots[i]["induction"]["active"]
                and (i - 1) in eligible and (i + 1) in eligible and not np.isnan(typical_kw[i])):
            room = float(day_kw[i]) - float(typical_kw[i]) - _used_by_ev_ac(slots[i])
            if room >= INDUCTION_CREDIT_BRIDGE_KW:
                left[i] = room
    for a, b in _runs([i in left for i in range(n)]):
        idx = list(range(a, b + 1))
        if max(left[i] for i in idx) < peak_needed:
            continue
        if len(idx) > INDUCTION_CREDIT_MAX_RUN:
            m = INDUCTION_CREDIT_MAX_RUN
            start = max(range(len(idx) - m + 1), key=lambda st: sum(left[idx[st + t]] for t in range(m)))
            idx = idx[start:start + m]
        for i in idx:
            credit = round(min(rating, left[i]), 3)
            if auto:
                slots[i]["induction"] = {"active": True, "confidence": INDUCTION_CREDIT_CONFIDENCE,
                                         "attributed_kw": credit, "trend": "within_day"}
                slots[i].setdefault("flags", []).append(
                    f"INDUCTION CREDITED: inside a cooking window the reading is {left[i]:.2f}kW above typical "
                    f"beyond what ev/ac account for, in a cooking-shaped run; credited to induction first "
                    f"({credit:.2f}kW, low confidence)")
            else:
                slots[i].setdefault("flags", []).append(
                    f"WINDOW ELEVATION FLAG: inside a cooking window the reading is {left[i]:.2f}kW above "
                    "typical beyond what ev/ac account for, in a cooking-shaped run, and induction is not marked")
    return slots


def credit_ev_in_windows(slots, day_kw, budget, ev_history=None, boundary_context=None,
                         auto=AUTO_CREDIT_EV_IN_WINDOWS):
    """EV counterpart of credit_induction_in_windows. Before this existed, EV
    was only marked when the model chose to, or when a reading exceeded the
    whole declared-equipment budget - so a household with plenty of room for
    AC *and* an EV never got an EV, and the room was reported as unexplained.

    Inside the EV windows (EV_WINDOWS_HR), per slot:
        headroom = reading - the day's lowest reading (ordinary equipment)
                   - ac attribution - induction attribution
                   - EV_ORDINARY_ALLOWANCE_KW (fans/TV etc. above the floor)
    A run of slots with headroom >= EV_CREDIT_MIN_KW that lasts at least
    EV_MIN_DURATION_SLOTS (counting a steady level continuing across midnight
    when the run touches the day's edge) is credited to ev, sized to the
    headroom and capped at the household's EV ceiling, at low confidence.

    Additive only: never removes or shrinks an ac/induction call, and never
    touches a slot where ev is already marked. It must run AFTER
    credit_induction_in_windows so induction keeps its priority in the evening
    cooking window - ev takes what induction and ac leave. Every credited slot
    says so in its flags. With auto=False it only flags."""
    n = len(slots)
    floor = float(np.min(day_kw))
    strongest = (ev_history or {}).get("strongest_kw")
    ev_ceiling = max(EV_SOFT_CEILING_KW, strongest * 1.1) if strongest else EV_SOFT_CEILING_KW
    room = {}
    for i, s in enumerate(slots):
        if not _in_ev_window(i) or s["ev"]["active"]:
            continue
        used = ((s["ac"]["attributed_kw"] if s["ac"]["active"] else 0.0)
                + (s["induction"]["attributed_kw"] if s["induction"]["active"] else 0.0))
        r = float(day_kw[i]) - floor - used - EV_ORDINARY_ALLOWANCE_KW
        if r >= EV_CREDIT_MIN_KW:
            room[i] = r
    for a, b in _runs([i in room for i in range(n)]):
        length = _stitched_len(a, b, n, day_kw, boundary_context)
        if length < EV_MIN_DURATION_SLOTS:
            continue
        for k in range(a, b + 1):
            credit = round(min(room[k], ev_ceiling), 3)
            if auto:
                slots[k]["ev"] = {"active": True, "confidence": EV_CREDIT_CONFIDENCE,
                                  "attributed_kw": credit, "trend": "within_day"}
                slots[k].setdefault("flags", []).append(
                    f"EV CREDITED: inside an EV window there is {room[k]:.2f}kW of headroom beyond the day's "
                    f"floor, ac and induction, in a {length}-slot run; credited to ev ({credit:.2f}kW, low confidence)")
            else:
                slots[k].setdefault("flags", []).append(
                    f"EV HEADROOM FLAG: inside an EV window there is {room[k]:.2f}kW of headroom beyond the day's "
                    f"floor, ac and induction, in a {length}-slot run, and ev is not marked")
    return slots


def gate_by_ordinary_floor(slots, day_kw, budget):
    """Match only what is possible. Ordinary equipment (fridge, lights, fans,
    standby) always draws something, and the day's own lowest reading is the
    least it can be. A reading at that level leaves no room for an appliance:
    an AC unit alone draws about 1.8kW, so 'AC on' at a reading 0.05kW above
    the floor is not possible. A utility marked where the reading is not far
    enough above the floor for its smallest plausible draw is switched off, and
    the slot says so. (Same-day only - uses nothing about other days. A
    utility running all day would only raise this floor, which errs toward
    under-marking, never over-marking.)"""
    floor = float(np.min(day_kw))
    need = {"induction": MIN_DRAW_KW["induction"], "ev": MIN_DRAW_KW["ev"],
            "ac": max(0.5, AC_MIN_UNIT_FRACTION * budget["ac_unit_kw"])}
    for i, s in enumerate(slots):
        room = float(day_kw[i]) - floor
        for key in ("induction", "ev", "ac"):
            if s[key]["active"] and room < need[key]:
                if key == "ac":
                    s[key] = {"active": False, "confidence": 0.0, "attributed_kw": 0.0, "units_running": 0}
                else:
                    s[key] = {"active": False, "confidence": 0.0, "attributed_kw": 0.0,
                              "trend": "insufficient_history"}
                s.setdefault("flags", []).append(
                    f"NOT POSSIBLE: {key} was marked, but the reading (kw={day_kw[i]:.2f}) is only "
                    f"{room:.2f}kW above this day's lowest reading ({floor:.2f}kW), less than the smallest "
                    f"plausible {key} draw ({need[key]:.2f}kW) - ordinary equipment alone explains it")
    return slots


def enforce_induction_timing(slots, window_slots, enforce=ENFORCE_INDUCTION_WINDOWS):
    """Follow the timings: induction belongs in the survey windows. The model's
    induction calls more than 30 minutes outside every window are removed (or
    only flagged when enforce=False). A household with no windows has nothing
    to follow and is left alone."""
    if not window_slots:
        return slots
    n = len(slots)
    allowed = set(window_slots)
    for w in window_slots:
        if w - 1 >= 0:
            allowed.add(w - 1)
        if w + 1 < n:
            allowed.add(w + 1)
    for i, s in enumerate(slots):
        if s["induction"]["active"] and i not in allowed:
            if enforce:
                s["induction"] = {"active": False, "confidence": 0.0, "attributed_kw": 0.0,
                                  "trend": "insufficient_history"}
                s.setdefault("flags", []).append(
                    f"TIMING: induction at {s['time']} is more than 30 minutes outside every survey "
                    "cooking window - removed (induction follows its survey timings)")
            else:
                s.setdefault("flags", []).append(
                    f"TIMING FLAG: induction at {s['time']} is more than 30 minutes outside every survey cooking window")
    return slots


def overmatch_warnings(slots):
    """Day-level: most hours of a normal day have none of the three. Flags a
    day where a utility is matched to more hours than is plausible, or where
    nearly every hour has been given one."""
    n = len(slots)
    out = []
    n_ev = sum(s["ev"]["active"] for s in slots)
    n_ind = sum(s["induction"]["active"] for s in slots)
    n_any = sum(1 for s in slots if s["induction"]["active"] or s["ev"]["active"] or s["ac"]["active"])
    if n_ev > DAY_MAX_EV_SLOTS:
        out.append(f"DAY-LEVEL FLAG: ev is marked in {n_ev} of {n} slots - a charge lasts a few hours, "
                   "not most of the day; check whether it is being carried through hours it does not fit")
    if n_ind > DAY_MAX_INDUCTION_SLOTS:
        out.append(f"DAY-LEVEL FLAG: induction is marked in {n_ind} of {n} slots ({n_ind / 2:.0f} hours of "
                   "cooking) - more than a normal day; check")
    if n_any > DAY_MAX_ANY_FRACTION * n:
        out.append(f"DAY-LEVEL FLAG: one of induction, ev or ac is marked in {n_any} of {n} slots - most hours "
                   "of a normal day are just ordinary equipment, so this day is probably over-matched; check")
    return out


def flag_flat_plateau(slots, day_kw, budget):
    """Flag only. A run that holds a steady level for the EV minimum or longer,
    well above what ordinary equipment plus ONE AC unit could draw, is
    charger-shaped - AC compressors cycle and step, they don't hold a level for
    hours. Flagged when ev is marked in at most half of the run. Seen on real
    output: a 5-hour plateau at 8.0-8.4kW (spread ~5%) called "AC + ordinary
    equipment steady load". Not auto-marked: an inverter AC can also hold a
    level, and how often that happens hasn't been measured."""
    base = budget["non_ac_non_target_max_kw"] + budget["ac_unit_kw"]
    floor = FLAT_PLATEAU_MARGIN * base
    if not budget["complete"] or floor <= 0:
        return slots
    kw = np.asarray(day_kw, dtype=float)
    n, i = len(kw), 0
    while i < n:
        j = i
        while j + 1 < n:
            seg = kw[i:j + 2]
            if seg.max() - seg.min() <= FLAT_PLATEAU_SPREAD * seg.mean():
                j += 1
            else:
                break
        length = j - i + 1
        if length >= EV_MIN_DURATION_SLOTS and kw[i:j + 1].mean() >= floor:
            n_ev = sum(slots[k]["ev"]["active"] for k in range(i, j + 1))
            if n_ev * 2 <= length:
                seg = kw[i:j + 1]
                slots[i].setdefault("flags", []).append(
                    f"FLAT PLATEAU FLAG: {slots[i]['time']}-{slots[j]['time']} holds a steady {seg.mean():.1f}kW "
                    f"(spread {(seg.max() - seg.min()) / seg.mean():.0%}) for {length} slots, well above what "
                    f"ordinary equipment plus one AC unit draws ({base:.1f}kW), and ev is marked in only "
                    f"{n_ev} of them - a plateau like this is charger-shaped (AC cycles and steps); check")
            i = j + 1
        else:
            i += 1
    return slots


# --------------------------------------------------------------------------
# A large excess left with nothing active at all needs to be at least THIS
# plausible for AC before it's worth flagging - half a unit's draw, so a
# genuinely tiny reading doesn't trigger this on every household.
AC_HIKE_MIN_FRAC = 0.5
AC_FALLBACK_MIN_SLOTS = 2
AC_FALLBACK_MAX_SLOTS = 16
AC_FALLBACK_CONFIDENCE = 0.35
AC_HISTORY_SUPPORT_DAYS = 2
AC_HISTORY_CONFIDENCE = 0.45


def flag_ac_never_considered(slots, day_kw, typical_kw, budget, window_slots=None):
    """PER-SLOT, not day-level (flag_unattributed_excess only fires on 6+
    unexplained slots in a day, which a single real hike never reaches).
    Seen on real output: three of a day's biggest single-slot spikes
    (3.19kW, 5.55kW, 4.43kW) were each left as "verdict: none" with AC never
    named as a candidate in the reasoning at all - even though the
    household's own AC ceiling could explain them, and even though the
    model DID consider AC correctly for two much smaller excesses the same
    day. No other check catches this: flag_ac_calls only checks a slot
    already marked ac-active, flag_implausible_ac_claim only checks a slot
    that already claims AC, and the day-level check needs 6+ such slots to
    fire. This closes that gap directly: any slot with nothing active at
    all, where the excess over typical is at least AC_HIKE_MIN_FRAC of one
    ac_unit_kw (or, inside a cooking window, could plausibly be
    induction+AC together), is flagged - regardless of run length, since a
    single 30-minute spike is exactly the case the day-level check misses.
    Flag only: AC may genuinely not be the answer, this just makes sure it
    was actually weighed, not silently skipped."""
    if budget["ac_units"] <= 0 or typical_kw is None:
        return slots
    unit_kw = budget["ac_unit_kw"]
    need = AC_HIKE_MIN_FRAC * unit_kw
    for i, s in enumerate(slots):
        if s["induction"]["active"] or s["ev"]["active"] or s["ac"]["active"]:
            continue
        typ = typical_kw[i]
        if typ is None or np.isnan(typ):
            continue
        excess = float(day_kw[i]) - float(typ)
        if excess < need:
            continue
        in_window = bool(window_slots and i in window_slots)
        cap = budget["ac_total_kw"] + (budget["induction_max_kw"] if in_window else 0)
        if excess > cap * BUDGET_TOL:
            continue  # too big for AC (or AC+induction) to explain at all - a different check's job
        combo = "AC, or induction+AC," if in_window else "AC"
        s.setdefault("flags", []).append(
            f"AC NOT CONSIDERED: excess {excess:.2f}kW over typical is left as nothing active, but "
            f"{combo} could plausibly explain it (ac_unit_kw={unit_kw:.2f}kW, ac_total_kw={budget['ac_total_kw']:.2f}kW) "
            "- check whether it was actually weighed or just skipped")
    return slots


# --------------------------------------------------------------------------
# Matching ALL the surveyed equipment (not just induction / ev / ac).
# The survey gives every appliance's rating but a TIME OF DAY only for the
# cooktop, so the hours below are ASSUMED defaults - tune them here. Each entry
# is (weight by half-hour slot, duty): expected kW in a slot = the row's total
# running_kw x duty x weight[slot]. Duty is the share of the rated total
# expected on at once (10 tube lights are never all on together; a fridge
# compressor runs part of the time; a mixer runs minutes).
# The SHAPE (weight) is assumed; the SCALE is calibrated per household/day in
# allocate_equipment from that day's own quiet slots.
# --------------------------------------------------------------------------
def _profile(default, ranges):
    w = np.full(48, float(default))
    for start_h, end_h, weight in ranges:
        w[int(round(start_h * 2)):int(round(end_h * 2))] = weight
    return w

_LIGHTING = _profile(0.1, [(5, 7, 0.5), (7, 17.5, 0.05), (17.5, 19, 0.7), (19, 22.5, 1.0), (22.5, 24, 0.5)])
# TV: strictly 9am-11pm, zero outside that - a household's own TV simply isn't
# running at 6am or 1am, so this is a hard architectural cap, not just a low
# weight (a low-but-nonzero weight still lets it silently absorb consumption
# at any hour; zero means it structurally cannot).
_TV = _profile(0.0, [(9, 12, 0.2), (12, 17, 0.15), (17, 23, 1.0)])
# Washing machine: a real cycle is one discrete ~45min-1.5h run, not a low
# hum spread across 6am-6pm. Narrowed to two realistic windows (morning
# most likely, a smaller afternoon chance) and zero everywhere else, so it
# can no longer contribute anything at all outside those hours - the fix
# for "can't be on for 24 slots" is architectural (weight=0), not just a
# smaller number.
_WASHING_MACHINE = _profile(0.0, [(6, 10, 1.0), (13, 16, 0.3)])
EQUIPMENT_TIMING = {
    # always on, compressor cycles
    "fridge":          (_profile(1.0, []), 0.35),
    # dark hours only: evening peak, some pre-dawn, almost nothing in daylight
    # duty is set per-row from qty (see _timing_for) - not used here directly
    "tube light":      (_LIGHTING, None),
    "bulb":            (_LIGHTING, None),
    # on while people are home, a bit more overnight; never every fan at once
    "fan":             (_profile(0.6, [(22, 24, 0.8), (0, 6, 0.8)]), 0.35),
    "television":      (_TV, 0.5),
    "washing machine": (_WASHING_MACHINE, 0.35),
    # water pump: morning and early-evening fill
    "motor":           (_profile(0.05, [(5.5, 8, 0.8), (17, 19, 0.6)]), 0.3),
    # mixer/grinder timing is DERIVED PER HOUSEHOLD from their own real
    # survey_confirmed_windows (the same windows induction uses), not an
    # assumed clock time - see the window_slots handling in allocate_equipment.
    # These entries are only the FALLBACK for a household with no windows at all.
    "mixer":           (_profile(0.0, [(6, 9.5, 0.6), (11, 13.5, 0.4), (17, 20.5, 0.6)]), 0.15),
    "grinder":         (_profile(0.0, [(6, 9, 0.5), (16, 19.5, 0.5)]), 0.15),
}
_TIMING_BY_TYPE = {"lighting": "tube light", "fan": "fan", "fridge": "fridge", "motor": "motor"}
_GENERIC_TIMING = (_profile(0.3, [(0, 5, 0.0), (23, 24, 0.0)]), 0.2)     # unknown appliance: daytime/evening, small
# Meal-prep appliances whose timing is tied to the real cooking windows.
_COOKING_TIED_SUBTYPES = ("mixer", "grinder")
# Typical number of INDIVIDUAL lights lit at once, regardless of how many the
# household owns - duty = min(1.0, this / qty), so a household with 20 tube
# lights doesn't get 20x the expected draw of one with 2 (10 lights on at
# once is not realistic; ~2-3 usually are).
LIGHTING_TYPICAL_ON = 2.5


def _timing_for(row):
    sub = str(row.get("subtype", "")).strip().lower()
    if sub in EQUIPMENT_TIMING:
        weight, duty = EQUIPMENT_TIMING[sub]
        if duty is None:  # lighting: duty depends on this row's own qty
            qty = int(row["qty"]) if pd.notna(row.get("qty")) and row["qty"] else 1
            duty = min(1.0, LIGHTING_TYPICAL_ON / qty)
        return weight, duty
    return EQUIPMENT_TIMING.get(_TIMING_BY_TYPE.get(row["type"], ""), _GENERIC_TIMING)


def allocate_equipment(slots, day_kw, eq_rows, window_slots=None, record_calibration=True):
    """Match every surveyed appliance to each slot, with times of day that make
    sense, and never more than the meter read. The three utilities (induction,
    ev, ac) are whatever the model/code settled on; the ORDINARY equipment
    (fridge, lights, fans, TV, mixer, grinder, washing machine, motor, ...) is
    then matched to what is LEFT of the reading: expected draw = rated total x
    duty x time-of-day weight x calib, scaled down proportionally if it would
    exceed what is left. Whatever is still left is reported as `unexplained_kw`,
    never forced onto an appliance - quiet hours are explained by ordinary
    equipment, not by a utility, and a large leftover honestly says something
    unsurveyed (or a duty set too low) is running.

    window_slots: this household's REAL survey_confirmed_windows (the same
    set induction uses) - when given, mixer and grinder are weighted 1.0
    inside those actual windows and near-zero outside them, instead of an
    assumed clock time. A household with no windows falls back to
    EQUIPMENT_TIMING's assumed meal-time profile for these two.

    calib is a household/day-specific SCALE on the assumed SHAPE: the median
    reading over this day's quiet slots (no utility marked) divided by what the
    assumed profile predicts for those same slots, clipped to
    [CALIB_MIN, CALIB_MAX]. It lets a household that genuinely runs more
    ordinary load than the generic assumption show less spurious 'unexplained'
    (the old logic could only scale DOWN). The proportional scale-down below
    still guarantees the total never exceeds the reading.

    Adds to every slot:
      balance         {induction, ev, ac, <each ordinary appliance>: kW}
      unexplained_kw  reading - everything matched (>= 0)
    Sum of balance + unexplained_kw equals the meter reading."""
    cooking_weight = None
    if window_slots:
        cooking_weight = np.full(48, 0.05)
        for i in window_slots:
            cooking_weight[i] = 1.0

    rows, used_keys = [], set()
    for _, r in eq_rows.iterrows():
        if r["type"] in COOKTOP_TYPES or r["type"] == "ac" or pd.isna(r["running_kw"]):
            continue
        weight, duty = _timing_for(r)
        sub = str(r.get("subtype", "")).strip().lower()
        if cooking_weight is not None and sub in _COOKING_TIED_SUBTYPES:
            weight = cooking_weight
        key = f"{r['type']}:{r['subtype']}" if r["type"] in ("other", "lighting") else str(r["type"])
        while key in used_keys:
            key += "#2"
        used_keys.add(key)
        rows.append((key, float(r["running_kw"]), weight, duty))

    calib = 1.0
    quiet = [i for i, s in enumerate(slots) if not any(s[k]["active"] for k in ("induction", "ev", "ac"))]
    if rows and len(quiet) >= CALIB_MIN_QUIET_SLOTS:
        exp_q = float(np.median([sum(kw * duty * float(w[i]) for _, kw, w, duty in rows) for i in quiet]))
        obs_q = float(np.median([day_kw[i] for i in quiet]))
        if exp_q > 0:
            calib = float(np.clip(obs_q / exp_q, CALIB_MIN, CALIB_MAX))
    if slots and record_calibration:
        slots[0].setdefault("flags", []).append(
            f"CALIBRATION: ordinary-equipment scale x{calib:.2f} from this day's {len(quiet)} quiet slots")

    for i, s in enumerate(slots):
        actual = float(day_kw[i])
        util = {k: (float(s[k]["attributed_kw"]) if s[k]["active"] else 0.0) for k in ("induction", "ev", "ac")}
        remaining = max(actual - sum(util.values()), 0.0)
        expected = {key: kw * duty * float(w[i]) * calib for key, kw, w, duty in rows}
        total = sum(expected.values())
        scale = remaining / total if total > remaining and total > 0 else 1.0
        balance = {k: round(v, 3) for k, v in util.items()}
        balance.update({k: round(v * scale, 3) for k, v in expected.items()})
        s["balance"] = balance
        s["unexplained_kw"] = round(max(actual - sum(balance.values()), 0.0), 3)
    return slots


def credit_sustained_ac_from_unexplained(slots, budget, ac_history=None):
    """Conservatively credit plausible AC left unexplained after surveyed
    ordinary equipment is allocated. A sustained residual is evidence to
    consider AC, not proof; keep the confidence low and leave any amount above
    the surveyed AC ceiling unexplained. Typical load is deliberately not a
    veto because recurring AC can already be present in that baseline.
    ac_history contains the number of recent days with AC active at each
    half-hour, and can raise confidence when the same-time pattern recurs."""
    if budget["ac_units"] <= 0 or budget["ac_total_kw"] <= 0:
        return slots

    if ac_history is None:
        history = np.zeros(len(slots), dtype=int)
    else:
        history = np.asarray(ac_history, dtype=int)
        if history.shape != (len(slots),):
            raise ValueError(
                f"ac_history must have one count per slot ({len(slots)}); got shape {history.shape}"
            )

    minimum = max(0.5, AC_HIKE_MIN_FRAC * budget["ac_unit_kw"])
    eligible = [
        not s["ac"]["active"]
        and not s["ev"]["active"]
        and float(s.get("unexplained_kw", 0.0)) >= minimum
        for s in slots
    ]
    for start, end in _runs(eligible):
        run_length = end - start + 1
        if run_length < AC_FALLBACK_MIN_SLOTS or run_length > AC_FALLBACK_MAX_SLOTS:
            continue
        for i in range(start, end + 1):
            slot = slots[i]
            remaining = max(float(slot.get("unexplained_kw", 0.0)), 0.0)
            attributed = min(remaining, budget["ac_total_kw"])
            if attributed < minimum:
                continue
            units = min(
                budget["ac_units"],
                max(1, int(np.ceil(attributed / budget["ac_unit_kw"] - 1e-9))),
            )
            supported_days = int(history[i])
            confidence = (AC_HISTORY_CONFIDENCE if supported_days >= AC_HISTORY_SUPPORT_DAYS
                          else AC_FALLBACK_CONFIDENCE)
            slot["ac"] = {
                "active": True,
                "confidence": confidence,
                "attributed_kw": round(attributed, 3),
                "units_running": units,
            }
            slot["balance"]["ac"] = round(attributed, 3)
            slot["unexplained_kw"] = round(max(remaining - attributed, 0.0), 3)
            model_reasoning = str(slot.get("reasoning", "")).strip()
            note = (
                f"Post-processing AC plausibility check: credited {attributed:.2f}kW at low "
                f"confidence because a {run_length}-slot unexplained-load run fits surveyed AC"
                + (f" and AC was detected at this time on {supported_days} recent day(s)." if supported_days else ".")
            )
            slot["reasoning"] = f"{model_reasoning} {note}".strip()
            slot.setdefault("flags", []).append(
                f"AC PLAUSIBILITY CREDITED: {attributed:.2f}kW of a {run_length}-slot sustained "
                f"unexplained-load run was assigned to surveyed AC at low confidence ({units} unit(s)); "
                "adjacent slots support a run"
                + (f" and {supported_days} recent day(s) had AC active at this time" if supported_days else "")
                + "; this is an estimate, not confirmed AC use"
            )
    return slots


def day_energy(slots, day_kw):
    """kWh per equipment over the day (each 30-minute slot = kW x 0.5)."""
    keys = list(slots[0]["balance"].keys()) if slots else []
    out = {k: round(sum(s["balance"][k] for s in slots) * 0.5, 3) for k in keys}
    out["unexplained"] = round(sum(s["unexplained_kw"] for s in slots) * 0.5, 3)
    out["meter_total"] = round(float(np.sum(day_kw)) * 0.5, 3)
    return out
def stack_induction_on_ev_in_windows(slots, day_kw, budget, window_slots):
    """Inside a survey window, an EV run's steady level belongs to the EV; any
    rise ABOVE that level in a window slot is induction stacked on top. Induction
    is credited first (up to its rating), and EV is trimmed to what is left.
    Never removes ev - only splits the reading. Says so in the flags."""
    rating = budget["induction_max_kw"]
    if not window_slots or rating <= 0:
        return slots
    for i, j in _runs([s["ev"]["active"] for s in slots]):
        plateau = float(np.median(day_kw[i:j + 1]))
        for k in range(i, j + 1):
            s = slots[k]
            if k not in window_slots or s["induction"]["active"]:
                continue
            extra = float(day_kw[k]) - plateau
            if extra < INDUCTION_CREDIT_MIN_KW:
                continue
            ind = round(min(rating, extra), 3)
            ac_a = s["ac"]["attributed_kw"] if s["ac"]["active"] else 0.0
            s["induction"] = {"active": True, "confidence": INDUCTION_CREDIT_CONFIDENCE,
                              "attributed_kw": ind, "trend": "within_day"}
            s["ev"]["attributed_kw"] = round(max(float(day_kw[k]) - ind - ac_a, 0.0), 3)
            s.setdefault("flags", []).append(
                f"STACKED INDUCTION: in a cooking window the reading ({day_kw[k]:.2f}kW) is {extra:.2f}kW above "
                f"the ev run's level ({plateau:.2f}kW) - credited {ind:.2f}kW to induction on top of ev")
    return slots

def enforce_ac_continuity(slots, day_kw, budget, boundary_context, prev_last_ac=None):
    """A session that was AC at 23:30 doesn't stop being AC at 00:00. If yesterday's
    last reading is well above ordinary equipment, is a steady level (or yesterday's
    last slot was labelled AC), and is a level AC + ordinary equipment can produce,
    the slots that keep following it are AC. Sized as reading - day floor - what
    ev/induction already claim, capped at the AC ceiling. EV-sized levels are left
    to enforce_boundary_continuity / enforce_ev_when_required. Flagged in every slot."""
    if not boundary_context or budget["ac_units"] <= 0 or prev_last_ac is False:
        return slots
    prev_tail, _ = boundary_context
    if not prev_tail:
        return slots
    floor = float(np.min(day_kw))
    unit_kw, ac_total, ac_units = budget["ac_unit_kw"], budget["ac_total_kw"], budget["ac_units"]
    need = max(0.5, AC_MIN_UNIT_FRACTION * unit_kw)
    near = [r["kw"] for r in reversed(prev_tail)]          # nearest-the-boundary first
    level = near[0]
    if level - floor < need:
        return slots
    if not prev_last_ac and _plateau_len(near) < 2:         # unknown label: need a steady level
        return slots
    if budget["complete"] and level > budget["max_ac_plus_other_kw"] * BUDGET_TOL:
        return slots                                        # too big for AC - that's an EV
    for k in range(len(slots)):
        s = slots[k]
        if s["ev"]["active"] or day_kw[k] < CONTINUITY_FLOOR_FRAC * level or day_kw[k] - floor < need:
            break
        used = ((s["induction"]["attributed_kw"] if s["induction"]["active"] else 0.0)
                + (s["ev"]["attributed_kw"] if s["ev"]["active"] else 0.0))
        att = min(ac_total, max(float(day_kw[k]) - floor - used, 0.0))
        if att < need:
            break
        was_on = s["ac"]["active"]
        s["ac"] = {"active": True, "confidence": 0.7, "attributed_kw": round(att, 3),
                   "units_running": max(1, min(ac_units, int(np.ceil(att / unit_kw - 1e-9)))) if unit_kw else 1}
        s.setdefault("flags", []).append(
            f"CONTINUITY-MARKED AC: kw={day_kw[k]:.2f} continues the {level:.2f}kW level from before "
            f"midnight" + ("" if was_on else "; the model left ac off here - a session doesn't stop being AC "
                          "because the date changed"))
    return slots

def gate_ev_by_typical(slots, day_kw, typical_kw):
    """Keep EV as a last resort: every attributed EV slot must exceed this
    household's same-time typical load by at least 80%. Missing, non-finite,
    or zero baselines cannot establish that threshold and fail closed."""
    actual = np.asarray(day_kw, dtype=float)
    if typical_kw is None:
        typical = np.full(len(slots), np.nan)
    else:
        typical = np.asarray(typical_kw, dtype=float)
        if typical.shape != (len(slots),):
            raise ValueError(
                f"typical_kw must have one value per slot ({len(slots)}); got shape {typical.shape}"
            )
    if actual.shape != (len(slots),):
        raise ValueError(
            f"day_kw must have one value per slot ({len(slots)}); got shape {actual.shape}"
        )

    for i, slot in enumerate(slots):
        if not slot["ev"]["active"]:
            continue
        baseline = typical[i]
        if not np.isfinite(baseline) or baseline <= 0:
            reason = "same-time typical baseline is unavailable or zero"
        elif actual[i] < EV_TYPICAL_MIN_MULTIPLE * baseline:
            threshold_kw = EV_TYPICAL_MIN_MULTIPLE * baseline
            reason = (
                f"actual {actual[i]:.2f}kW is below the EV threshold "
                f"of {threshold_kw:.2f}kW (1.8 x typical {baseline:.2f}kW)"
            )
        else:
            continue

        slot["ev"] = {
            "active": False,
            "confidence": 0.0,
            "attributed_kw": 0.0,
            "trend": "insufficient_history",
        }
        slot.setdefault("flags", []).append(
            f"EV LAST-RESORT GATE: {reason}; EV removed, use surveyed equipment/"
            "supported induction or AC, otherwise leave the load unexplained"
        )
    return slots


def remove_unsurveyed_induction(slots, budget):
    """Do not report induction when the survey contains no cooktop rating."""
    if budget["induction_max_kw"] > 0:
        return slots
    for slot in slots:
        if not slot["induction"]["active"]:
            continue
        slot["induction"] = {
            "active": False,
            "confidence": 0.0,
            "attributed_kw": 0.0,
            "trend": "insufficient_history",
        }
        slot.setdefault("flags", []).append(
            "UNSURVEYED COOKTOP: induction was removed because no cooktop is listed "
            "for this consumer; confirm the appliance survey before attributing induction"
        )
    return slots


def postprocess_day(result, day_kw, eq_rows, typical_kw=None, sanctioned_kw=None, ev_history=None,
                    boundary_context=None, prev_last_ev=None, prev_last_ac=None, ac_history=None):
    """Everything that happens AFTER the model answers, in one place (used by
    disaggregate_day, the batch runner and the manual-reasoning helper, so
    they cannot drift apart): corrections first, so every later check sees
    the corrected state, then flags.

    prev_last_ev: whether the PREVIOUS day's last slot was labelled ev (pass it
    from the previous day's result when running days in order); None = unknown,
    and boundary continuity falls back to the plateau-shape test."""
    slots = _ensure_ac(result["slots"])
    for i, s in enumerate(slots):
        s["actual_kw"] = round(float(day_kw[i]), 3)  # code-added: the meter reading itself, not part of the model's schema
    budget = compute_power_budget(eq_rows)
    slots = remove_unsurveyed_induction(slots, budget)
    window_slots = _parse_windows_to_slots(eq_rows)
    cook = eq_rows[eq_rows.type.isin(COOKTOP_TYPES)]
    induction_ceiling = (float(cook.running_kw.dropna().sum())
                         if not cook.empty and cook.running_kw.notna().any() else None)

    # Trim to the meter first, so a bogus AC claim can't distort the EV share
    # computed below; trim again afterwards so the invariant (attributions
    # never exceed the reading) holds for everything code itself marked.
    # Follow the timings and match only what is possible - before anything
    # else builds on the model's calls.
    slots = gate_by_ordinary_floor(slots, day_kw, budget)
    slots = gate_ev_by_typical(slots, day_kw, typical_kw)
    slots = reconcile_attributions(slots, day_kw, budget)
    # Reclassify BEFORE enforcing timings: a long, EV-sized run the model
    # labeled induction outside a window is really an ev, and would otherwise
    # be deleted as mistimed induction before that was noticed.
    slots = reclassify_induction_as_ev(slots, day_kw, ev_history=ev_history, typical_kw=typical_kw,
                                       window_slots=window_slots)
    slots = gate_ev_by_typical(slots, day_kw, typical_kw)
    slots = enforce_induction_timing(slots, window_slots)
    # A charge straddling midnight is ONE session: follow the level across the
    # boundary and replace any AC call on it, before the budget rule runs.
    slots = enforce_boundary_continuity(slots, day_kw, budget, boundary_context,
                                        ev_history=ev_history, prev_last_ev=prev_last_ev)
    slots = enforce_ev_when_required(slots, day_kw, budget, window_slots, sanctioned_kw=sanctioned_kw,
                                     boundary_context=boundary_context, ev_history=ev_history)
    slots = gate_ev_by_typical(slots, day_kw, typical_kw)
    slots = stack_induction_on_ev_in_windows(slots, day_kw, budget, window_slots)
    slots = enforce_ac_continuity(slots, day_kw, budget, boundary_context, prev_last_ac=prev_last_ac)
    # Induction is sized LAST, after ev and ac are settled, so it only claims
    # what they leave (sized first, it swallowed a whole 8kW ev plateau's
    # excess and was capped at full power for three hours).
    slots = fill_induction_attribution(slots, day_kw, typical_kw, budget)
    slots = credit_induction_in_windows(slots, day_kw, typical_kw, budget, window_slots)
    # Estimate ordinary surveyed loads first, then check sustained unexplained
    # load for AC before the automatic EV-window fallback gets a chance to use it.
    slots = allocate_equipment(
        slots, day_kw, eq_rows, window_slots=window_slots, record_calibration=False)
    slots = credit_sustained_ac_from_unexplained(slots, budget, ac_history=ac_history)
    # EV windows: whatever headroom induction and ac leave, inside 00:00-09:00
    # and 18:00-23:30, is credited to ev. AFTER induction so induction keeps
    # its priority in the evening cooking window.
    slots = credit_ev_in_windows(slots, day_kw, budget, ev_history=ev_history,
                                 boundary_context=boundary_context)
    slots = gate_ev_by_typical(slots, day_kw, typical_kw)
    slots = reconcile_attributions(slots, day_kw, budget)
    slots = derive_trends(slots, day_kw, boundary_context)
    # Soft start-hour prior, AFTER derive_trends so carried_in runs are exempt.
    slots = apply_ev_timing_lean(slots, ev_history=ev_history)

    slots = allocate_equipment(slots, day_kw, eq_rows, window_slots=window_slots)
    slots = credit_sustained_ac_from_unexplained(slots, budget, ac_history=ac_history)

    slots = flag_ceilings(slots, induction_ceiling, day_kw, sanctioned_kw=sanctioned_kw, ev_history=ev_history)
    slots = flag_ev_duration(slots)
    slots = flag_induction_duration(slots, window_slots=window_slots)
    slots = flag_boundary_continuity_mismatch(slots, boundary_context, typical_kw=typical_kw)
    slots = flag_reasoning_window_mismatch(slots, window_slots)
    slots = flag_induction_hedge(slots, window_slots)
    slots = flag_ac_calls(slots, budget)
    slots = flag_stacking(slots, day_kw, window_slots, budget)
    slots = flag_implausible_ac_claim(slots, day_kw, eq_rows, typical_kw=typical_kw)
    slots = flag_sustained_near_max(slots, day_kw, budget, boundary_context)
    slots = flag_flat_plateau(slots, day_kw, budget)
    slots = flag_ac_never_considered(slots, day_kw, typical_kw, budget, window_slots=window_slots)
    day_warning = flag_unattributed_excess(slots, day_kw, typical_kw)
    result["slots"] = slots
    result["day_warnings"] = ([day_warning] if day_warning else []) + overmatch_warnings(slots)
    result["day_energy_kwh"] = day_energy(slots, day_kw)
    return result


def disaggregate_day(scno, date, day_kw, eq_rows, store=None, typical_kw=None, recent_profile=None,
                      sanctioned_kw=None, ev_history=None, induction_history=None, detector_reliable=None,
                      boundary_context=None, prev_last_ev=None, prev_last_ac=None, ac_history=None):
    store = store or RagStore()
    card_for_query = {"sanctioned_kw": None,
                       "known_equipment": [{"type": r.type} for _, r in eq_rows.iterrows()]}
    query = build_retrieval_query(card_for_query) + " appliance timing duration continuity induction ev"
    chunks = store.search(query, k=RAG_TOP_K)
    search_text = format_search_results(chunks) if chunks else "(no results found)"

    day_card = build_day_card(scno, date, day_kw, eq_rows, typical_kw=typical_kw,
                               recent_profile=recent_profile, sanctioned_kw=sanctioned_kw,
                               ev_history=ev_history, induction_history=induction_history,
                               detector_reliable=detector_reliable, boundary_context=boundary_context)
    user_msg = f"{json.dumps(day_card)}\nResource: Search Results: {search_text}"

    result = _call_day(user_msg)
    result = postprocess_day(result, day_kw, eq_rows, typical_kw=typical_kw, sanctioned_kw=sanctioned_kw,
                             ev_history=ev_history, boundary_context=boundary_context,
                             prev_last_ev=prev_last_ev, prev_last_ac=prev_last_ac,
                             ac_history=ac_history)
    result["retrieved_chunks"] = [{"n": i + 1, "text": c["text"]} for i, c in enumerate(chunks)]
    return result


if __name__ == "__main__":
    from loader import build_residuals, load_readings, load_equipment, build_recent_profile
    from episodes import load_fridge_kw
    from feature_cards import build_card
    R, good_days, cons, scales = build_residuals()
    _, equip = load_equipment()
    df = load_readings()

    import sys
    scno = sys.argv[1] if len(sys.argv) > 1 else R.columns[0]
    date = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else good_days[0]

    day = df[(df.scno == scno) & (df.ts.dt.normalize() == date)].sort_values("ts")
    if len(day) != 48:
        print(f"day {date.date()} for {scno[-6:]} doesn't have 48 clean readings ({len(day)} found) - pick another")
        sys.exit(1)
    eq_rows = equip[equip.scno == scno]
    typical_kw = build_typical_profile(scales, scno)
    recent_profile = build_recent_profile(df, scno, good_days, target_date=date)
    n_recent_days = recent_profile[1]
    if n_recent_days < 5:
        print(f"note: only {n_recent_days} days of trailing 14-day history available before "
              f"{date.date()} for {scno[-6:]} - recent_14d fields will be sparse/absent for some slots")
    sanctioned_kw = float(cons[cons.scno_meter == scno].sanctioned_kw.iloc[0]) if (cons.scno_meter == scno).any() else None
    boundary_context = build_boundary_context(df, scno, date)

    # Real multi-day EV/induction evidence, reusing feature_cards.py's
    # already-calibrated episode detection (episodes.py under the hood).
    fridge_kw = load_fridge_kw()
    n_days = R.shape[0] // 48
    fc = build_card(scno, R, cons, equip, fridge_kw, n_days)

    # Single-day CLI run: yesterday's label isn't known, so continuity uses the
    # plateau-shape fallback. A batch loop over consecutive days should instead do:
    #     prev_last_ev = prev_last_ac = None
    #     for date in sorted(dates):
    #         result = disaggregate_day(..., prev_last_ev=prev_last_ev, prev_last_ac=prev_last_ac)
    #         last = result["slots"][-1]
    #         prev_last_ev = last["ev"]["active"] or None
    #         prev_last_ac = last["ac"]["active"] or None
    mapping = disaggregate_day(scno, date, day.kw.values, eq_rows, typical_kw=typical_kw,
                                recent_profile=recent_profile, sanctioned_kw=sanctioned_kw,
                                ev_history=fc.get("ev_candidate"), induction_history=fc.get("induction_candidate"),
                                detector_reliable=fc.get("detector_reliable"), boundary_context=boundary_context,
                                prev_last_ev=None, prev_last_ac=None)

    print(f"\n{scno[-6:]}  {date.date()}\n{'='*70}")
    for i, s in enumerate(mapping["slots"]):
        kw = day.kw.values[i]
        parts = []
        for key in ("induction", "ev"):
            item = s[key]
            if item["active"]:
                attributed_kwh = item["attributed_kw"] * 0.5
                trend_txt = "" if item["trend"] == "within_day" else f", {item['trend']}"
                parts.append(f"{key} {attributed_kwh:.2f}kWh (conf {item['confidence']:.1f}{trend_txt})")
        ac = s.get("ac", {})
        if ac.get("active"):
            parts.append(f"ac x{ac['units_running']} {ac['attributed_kw'] * 0.5:.2f}kWh (conf {ac['confidence']:.1f})")
        status = ", ".join(parts) if parts else "nothing active"
        actual_kwh = kw * 0.5
        wh_imp_equiv = round(kw * 500)
        print(f"\n{s['time']}   actual {actual_kwh:>6.2f} kWh  ({wh_imp_equiv} Wh)   {status}   [unexplained {s.get('unexplained_kw', 0) * 0.5:.2f} kWh]")
        print(f"    reasoning: {s.get('reasoning','')}")
        for flag in s.get("flags", []):
            print(f"    ! {flag}")

    if mapping.get("day_warnings"):
        print(f"\n{'='*70}")
        for w in mapping["day_warnings"]:
            print(f"DAY WARNING: {w}")