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
import json, time, os
import numpy as np, pandas as pd
import jsonschema
from openai import OpenAI
from judge_config import (HF_ENDPOINT_URL, HF_TOKEN, MODEL_ID, ENABLE_THINKING,
                           TEMPERATURE, MAX_TOKENS, TIMEOUT_S, RETRIES, RAG_TOP_K)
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
EV_SOFT_CEILING_KW = 7.8

_APPLIANCE_CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "active": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "attributed_kw": {"type": "number", "minimum": 0},
        "trend": {"enum": ["recurring", "new", "insufficient_history"]},
    },
    "required": ["active", "confidence", "attributed_kw", "trend"],
}

DAY_SLOT_SCHEMA = {
    "type": "object",
    "properties": {
        "time": {"type": "string"},
        "induction": _APPLIANCE_CALL_SCHEMA,
        "ev": _APPLIANCE_CALL_SCHEMA,
        "reasoning": {"type": "string"},
    },
    "required": ["time", "induction", "ev", "reasoning"],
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
DAY_MAX_TOKENS = 7000

# Day-mapping uses a higher temperature than the verdict call (TEMPERATURE
# in judge_config.py, kept low for that). A very low temperature combined
# with a long, repetitive 48-item JSON structure is close to textbook
# conditions for degenerate repetition - a real test run at 0.2 produced
# the exact same boilerplate reasoning for every single slot.
DAY_TEMPERATURE = 0.5

SYSTEM_DISAGGREGATE = """You are looking at ONE household's electricity meter readings for ONE \
day (48 readings, 30 minutes apart, midnight to midnight), deciding for EACH slot whether an \
INDUCTION/COOKTOP session is running and whether an EV is charging. You are NOT trying to fully \
explain every appliance's share of every slot's energy - only these two. You have the \
household's known equipment list (from a survey, for context/elimination) and search results \
with reference facts about how appliances typically behave.

For EVERY slot, work through these checks IN ORDER, and let your reasoning show which ones
actually decided the verdict - don't skip straight to a conclusion:

1. WHAT'S HERE: note the actual kw for this slot, and how it compares to typical_kw_this_slot
   (this household's own long-run median at this exact time-of-day) and the recent_14d band
   (low/median/high over just the last 14 days, plus recent_14d_n_days). These baselines
   already reflect this household's normal blend of fridge, ac, and everything else at this
   hour - you do NOT need to separately account for every appliance; you only need to judge
   whether TODAY's reading, relative to that baseline, looks like induction, looks like ev, or
   looks like neither. Treat typical/recent_14d as descriptive evidence about what's normal, not
   a hard ceiling - some slots naturally vary a lot, and a wide band with few recent_14d_n_days
   is weak evidence either way.
2. RULE OUT AN ORDINARY EXPLANATION - BUT NOT AS A VETO: before considering induction or ev,
   briefly consider whether the excess over typical/recent_14d is plausibly just ordinary
   equipment - especially ac, if this household has one. You do NOT need to compute an exact
   attributed_kw for ac or any other non-target appliance - just judge, using its running_kw_total
   as a rough ceiling and ordinary cycling behavior (a real ac session usually reads highest in
   its first slot or two, then drops to a lower, more variable level as it starts cycling - not
   one repeated flat value for hours), whether ac plausibly explains the ENTIRE excess on its
   own, with no timing reason to expect induction (outside any survey_confirmed_windows, or a
   step-down shape with no other supporting evidence). Only then set induction/ev to active=false
   and say so briefly (e.g. "excess plausibly ac alone, magnitude and shape fit, no cooktop
   window here"). AC and induction are NOT mutually exclusive - a hot afternoon with someone
   cooking is completely normal, and a step-down in the reading from one slot to the next, INSIDE
   a survey_confirmed_windows range, is just as consistent with switching between dishes or
   burners as it is with ac cycling down. Do not let "ac could explain some of this" alone
   override a genuine timing+magnitude match for induction in step 3 - weigh them together, and
   default toward induction when the slot falls inside a survey window and the previous slot(s)
   were also plausibly cooking. This "rule out ac alone" check is for slots OUTSIDE a cooktop
   window, or genuinely with no other evidence - always check step 4 first for whether a run
   belongs to ev instead of either ac or induction, before applying this rule.
3. INDUCTION - WINDOW-ANCHORED, AND A REAL MEAL CAN TAKE A WHILE: if the equipment list includes
   a cooktop/induction_stove entry with survey_confirmed_windows, that window is the strongest
   timing evidence you have for ANYTHING in this task. Magnitude and shape both work differently
   for induction than you might expect:
     a) attributed_kw MUST reflect the power AVERAGED OVER THE WHOLE 30-MINUTE SLOT - the same
        convention as every kw figure you're given (actual, typical_kw_this_slot, recent_14d all
        already work this way). running_kw_total is the appliance's nameplate rating for however
        long it's actually running, not an automatic value to report. A single cooking action is
        short (roughly 10-45 minutes) relative to the 30-minute slot, so its SLOT-AVERAGED power
        is usually well below nameplate even when the appliance itself is running at full power
        while it's on - e.g. a genuine 15-minute burst at a 1.8kW nameplate, sitting inside a
        30-minute slot, averages to roughly 1.8 x (15/30) = 0.9kW over that slot, not 1.8kW.
        Estimate attributed_kw from how much of the slot the session plausibly covers (a brief,
        sharp spike suggests a shorter fraction; an excess that persists for most/all of the slot
        suggests a larger fraction), not by defaulting to the nameplate ceiling just because
        induction is the right appliance. Do NOT require attributed_kw to be close to
        running_kw_total before calling induction active in the first place - a modest elevation
        above typical/recent_14d that falls INSIDE a survey_confirmed_windows range is real
        evidence for induction even when the resulting attributed_kw is a small fraction of
        running_kw_total.
     b) A FULL MEAL, though, is not one dish - preparing lunch or dinner routinely involves
        several dishes cooked in sequence (rice, then a curry, then something else) over an
        hour or more, not a single isolated 10-45 minute burst. Do NOT default to "too long,
        must be something else" just because several CONSECUTIVE slots inside the same
        survey_confirmed_windows range are elevated - that is exactly what a real multi-dish
        session looks like at 30-minute resolution: a run of elevated readings, possibly
        stepping up and down as different dishes/burners come on and off, all still comfortably
        inside the window. Only treat a long run as suspicious (see step 2) when it extends
        meaningfully PAST the edges of survey_confirmed_windows, or when the magnitude is only
        explicable by exceeding what induction could plausibly produce even combined with
        another known appliance.
     f) DO NOT HEDGE - COMMIT OR DON'T: if a slot is inside a survey_confirmed_windows range and
        the excess is real, but the TOTAL excess is bigger than induction's own running_kw_total
        (e.g. an evening excess of 3kW against an induction ceiling of 1.8kW - very plausibly
        induction cooking PLUS ac running at the same time, which step 2 already tells you is
        normal, not mutually exclusive), and step 4's EV criteria do NOT apply to this run, set
        induction active=true, with attributed_kw capped at (or a little under) running_kw_total -
        never inflate attributed_kw past the ceiling to try to cover the rest, and never write
        "could be induction" or similar hedging language in your reasoning while leaving
        active=false. The leftover above induction's own ceiling doesn't need a structured
        explanation in this task (you are not tracking ac). But ALWAYS check step 4 first: a long,
        steady, charger-class-magnitude run does not become induction just because part of it
        falls inside a window - see step 4 for when a run belongs to ev instead.
     c) A reading elevated OUTSIDE every survey_confirmed_windows range is WEAK evidence for
        induction - the window is evidence against it just as much as it's evidence for it
        inside. Don't casually call induction active for an out-of-window spike, and don't
        carry an induction attribution across the window's edge into slots outside it.
     d) If the equipment entry includes sessions_per_day, treat it as a rough AVERAGE from the
        survey, not a ceiling - a real day's count varies in both directions (an extra snack or
        guest can push it above the average, a skipped meal below). Finding MORE candidate
        bursts than the average is just as normal as finding fewer; judge each on its own merits
        (a-c above), never suppress or force a count to match the average.
     e) If the card includes induction_history (this household's own longer-run statistics -
        days_seen, frac_days, median_kw, median_duration_h, median_start_hr), use it as context:
        does today's count, magnitude, and timing look like this household's normal cooking
        pattern - cite the actual numbers when you use it.
4. EV - THE LONG, SUSTAINED SIGNAL, AND IT TAKES PRIORITY OVER STEP 3(f) INSIDE A WINDOW: only
   set ev active=true when BOTH hold:
     a) the shape is a genuinely SUSTAINED plateau across MULTIPLE CONSECUTIVE slots (at least
        4 slots / 2 hours, unless the run touches the very first or last slot of the day, where
        the true length is unknown - see step 5) - never call ev active for a 1-2 slot isolated
        reading, no matter how large; that's cooking, a brief unsurveyed appliance, or noise.
     b) the magnitude fits an EV charger class from the search results (roughly 0.3-1.0kW for a
        2-wheeler, 3.0-3.6kW for a 4-wheeler slow charger, 6.3-7.6kW for a 4-wheeler fast
        charger) and is not already explained by step 2's ordinary-equipment check or a
        survey_confirmed_windows match.
   CHECK THIS BEFORE CONSIDERING INDUCTION: a run of 4+ consecutive slots at a steady,
   charger-class magnitude does not stop being a candidate ev session just because it happens to
   overlap a survey_confirmed_windows range - cooking and EV charging can coincide in time by
   chance. If a run meets BOTH criteria above (especially if it matches ev_history's
   strongest_kw/median_duration_h/median_start_hr for THIS household), label it ev, not
   induction, even though it's inside a window. Only fall back to crediting induction for part of
   a run like this if there's a genuinely distinguishing short burst ON TOP OF an otherwise-flat
   plateau (e.g. one slot spikes further above an otherwise steady ev-shaped run) - the flat
   majority of the run stays ev, not induction.
   If the card includes ev_history (days_seen, frac_days, strongest_kw, strongest_duration_h,
   median_start_hr), compare today's episode against it: a magnitude/timing close to
   strongest_kw and median_start_hr, on a household with frac_days already meaningfully above 0,
   is a much stronger case for ev than a similar-looking reading with no such history - cite the
   actual numbers.
5. MIDNIGHT IS NOT SPECIAL: if the card includes prev_day_tail_kw and/or next_day_head_kw (a few
   actual readings from just before this day started, or just after it ended - real meter data,
   not something you're solving), CHECK THEM BEFORE deciding what your first 1-2 slots are,
   every time they're present - not optional context to consult only if you happen to think of
   it. A high, steady reading at 00:00 that continues smoothly from a similarly high, steady
   prev_day_tail_kw is almost certainly the SAME session continuing - keep it labeled ev (an ev
   session does not become ac just because the calendar date changed), and cite the actual
   prev_day_tail_kw numbers in your reasoning (e.g. "kw=10.06 continues smoothly from
   prev_day_tail_kw's 23:30=10.34, still ev"). If your first slot's reasoning does not mention
   prev_day_tail_kw at all despite it being present, you've skipped this check - go back and use
   it. Likewise, if your last slot or two stays high and next_day_head_kw shows it continuing,
   say the session continues past this day's end rather than judging duration only from the 48
   slots you can see - don't assume a session starting at 00:00 or still elevated at 23:30 is
   short; it may simply be cut off by the day boundary.
6. TREND: for whichever of induction/ev you set active=true, state whether attributed_kw is
   RECURRING (matches induction_history/ev_history, or lacking that, recent_14d, for this hour)
   or NEW (clearly exceeds anything on record) or insufficient_history (not enough evidence
   either way). When active=false, still set trend to "insufficient_history" as a filler value -
   it isn't meaningful when nothing is active.
- attributed_kw for induction can never EXCEED that equipment's own running_kw_total (from the
  equipment list) - that's a ceiling, not a default; see step 3(a) for what value it should
  actually be for a partial-duration session. attributed_kw for ev has no survey ceiling but
  must stay within a plausible EV-charger-class magnitude and never exceed the slot's own actual
  kw - unlike induction, a real ev session (once it clears the 4-slot minimum in step 4) is
  genuinely running for the whole slot, so its attributed_kw is expected to sit close to its
  actual sustained draw, not be discounted for partial duration the way induction's is.
- When active=false, set attributed_kw to 0 and confidence low.
- Your reasoning for each slot MUST cite the actual numbers you used - e.g. "kw=3.56 vs
  typical=1.68, inside cooktop window 11:00-15:00, induction active" or "kw=0.31 matches
  typical=0.35, neither induction nor ev" - never generic reasoning that could apply to any slot.
- DO NOT USE INFORMATION THAT IS NOT IN THE EQUIPMENT LIST, THE READINGS, THE SEARCH RESULTS,
  OR ev_history/induction_history/prev_day_tail_kw/next_day_head_kw IF PROVIDED!
- Keep reasoning under 30 words per slot.
- Return exactly 48 slot objects, one per half-hour, in order starting at 00:00."""


def _client():
    return OpenAI(base_url=HF_ENDPOINT_URL.rstrip("/"), api_key=HF_TOKEN, timeout=TIMEOUT_S)

def _call_day(user_msg):
    client = _client()
    last_err = None
    for attempt in range(RETRIES):
        try:
            r = client.chat.completions.create(
                model=MODEL_ID, temperature=DAY_TEMPERATURE, max_tokens=DAY_MAX_TOKENS,
                messages=[{"role": "system", "content": SYSTEM_DISAGGREGATE},
                          {"role": "user", "content": user_msg}],
                extra_body={"chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}},
                response_format={"type": "json_schema",
                                  "json_schema": {"name": "day_mapping", "schema": DAY_SCHEMA, "strict": True}},
            )
            choice = r.choices[0]
            if choice.finish_reason == "length":
                raise RuntimeError(
                    f"response truncated at {DAY_MAX_TOKENS} tokens before the JSON closed - "
                    "raise DAY_MAX_TOKENS in disaggregate.py further")
            raw = json.loads(choice.message.content)
            jsonschema.validate(raw, DAY_SCHEMA)
            return raw
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"day mapping call failed after {RETRIES} attempts: {last_err}")


def build_boundary_context(df, scno, date, n_slots=6):
    """Raw actual kW (no model call, no solving - just the readings
    themselves) for the last n_slots of the PREVIOUS calendar day and the
    first n_slots of the NEXT calendar day. This is what lets the model
    recognize a session that straddles midnight as ONE continuing event
    instead of re-diagnosing it from scratch on each side of the boundary.
    Returns (prev_tail, next_head), each a list of
    {"time": "HH:MM (prev day)"/"(next day)", "kw": ...} or None if that
    adjacent day's data isn't available."""
    def _tail(target_date, take_last):
        day = df[(df.scno == scno) & (df.ts.dt.normalize() == target_date)].sort_values("ts")
        if len(day) != 48:
            return None
        rows = day.tail(n_slots) if take_last else day.head(n_slots)
        label = "prev day" if take_last else "next day"
        return [{"time": f"{ts.strftime('%H:%M')} ({label})", "kw": round(float(kw), 3)}
                for ts, kw in zip(rows.ts, rows.kw)]

    prev_tail = _tail(date - pd.Timedelta(days=1), take_last=True)
    next_head = _tail(date + pd.Timedelta(days=1), take_last=False)
    return prev_tail, next_head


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
    for i, (t, k) in enumerate(zip(times, day_kw)):
        r = {"time": t, "kw": round(float(k), 3)}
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
    if ev_history is not None:
        card["ev_history"] = ev_history
    if induction_history is not None:
        card["induction_history"] = induction_history
    if detector_reliable is not None:
        card["detector_reliable"] = bool(detector_reliable)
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
        total = (ind["attributed_kw"] if ind["active"] else 0) + (ev["attributed_kw"] if ev["active"] else 0)
        if sanctioned_kw is not None and total > sanctioned_kw + tol:
            s.setdefault("flags", []).append(
                f"CEILING FLAG: induction+ev ({total:.2f}kW) exceeds sanctioned load ({sanctioned_kw:.2f}kW)")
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


def reclassify_induction_as_ev(slots, day_kw, ev_history=None, min_slots=None):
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
    dropped - this is a correction, not a cover-up."""
    min_slots = min_slots or EV_MIN_DURATION_SLOTS
    flags = [s["induction"]["active"] for s in slots]
    strongest = (ev_history or {}).get("strongest_kw")
    frac_days = (ev_history or {}).get("frac_days", 0)
    ev_ceiling = EV_SOFT_CEILING_KW
    if strongest:
        ev_ceiling = max(ev_ceiling, strongest * 1.1)
    for i, j in _runs(flags):
        run_len = j - i + 1
        if run_len < min_slots:
            continue
        avg_kw = sum(day_kw[i:j + 1]) / run_len
        looks_like_ev = 3.0 <= avg_kw or (strongest is not None and avg_kw >= strongest * 0.7)
        if not looks_like_ev:
            continue
        for k in range(i, j + 1):
            s = slots[k]
            old_att = s["induction"].get("attributed_kw", 0.0)
            att = round(min(day_kw[k], ev_ceiling), 3)
            trend = "insufficient_history"
            if strongest is not None and frac_days:
                trend = "recurring" if att <= strongest * 1.15 else "new"
            s["induction"] = {"active": False, "confidence": 0.1, "attributed_kw": 0.0,
                               "trend": "insufficient_history"}
            s["ev"] = {"active": True, "confidence": 0.7, "attributed_kw": att, "trend": trend}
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
    given, rather than trusting that citing prev_day_tail_kw means it drew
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
        kw = s.get("_actual_kw")
        if kw is None:
            continue
        if kw >= last_prev_kw / tol_ratio and not s["ev"]["active"]:
            s.setdefault("flags", []).append(
                f"CONTINUITY FLAG: kw={kw:.2f} at this slot is close to the previous day's "
                f"final reading ({last_prev_kw:.2f}kW) but ev is not marked active here - check "
                "whether this is the same session mislabeled across the midnight boundary")
    return slots


_NO_WINDOW_PHRASES = ("no cooktop window", "outside every survey_confirmed_windows",
                      "outside 11:00-15:00", "outside 06:00-10:00", "outside 17:00-22:00",
                      "no cooktop window here")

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


_WINDOW_TIME_STRINGS = ("11:00-15:00", "06:00-10:00", "17:00-22:00", "11-15", "06-10", "17-22")

def flag_reasoning_window_mismatch(slots, window_slots):
    """Cross-checks a claim buried in free text (not any structured field)
    against the real, computed window membership. Seen in testing: the
    model settling into one repeated boilerplate reasoning line ("no
    cooktop window") for nearly every slot of a whole day, including slots
    that are genuinely inside all three of this household's survey
    windows - a degenerate-repetition failure, not a real per-slot
    judgement. This can't be caught by any structured-field guardrail
    since the claim never touches active/attributed_kw; it has to be
    checked against the reasoning text directly.
    Uses keyword co-occurrence (a window time string plus "inside"/
    "outside" somewhere in the same sentence) rather than one fixed
    phrase - a literal-phrase version missed cases like "Inside microwave
    window 06:00-10:00", where "window" breaks the exact substring match
    an induction-worded phrase list would expect."""
    if window_slots is None:
        return slots
    for i, s in enumerate(slots):
        text = s.get("reasoning", "").lower()
        in_window = i in window_slots
        mentions_window_time = any(t in text for t in _WINDOW_TIME_STRINGS)
        no_window_phrase = any(p in text for p in _NO_WINDOW_PHRASES)
        claims_outside = no_window_phrase or (mentions_window_time and "outside" in text)
        claims_inside = mentions_window_time and "inside" in text and "outside" not in text
        if in_window and claims_outside:
            s.setdefault("flags", []).append(
                "REASONING FLAG: text claims no cooktop window here, but this slot IS inside a "
                "survey_confirmed_windows range - check for boilerplate/repeated reasoning")
        elif not in_window and claims_inside:
            s.setdefault("flags", []).append(
                "REASONING FLAG: text claims this slot is inside a cooktop window, but it is NOT "
                "- check for boilerplate/repeated reasoning")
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
        if kw >= ratio * typ and kw > 1.0 and not s["induction"]["active"] and not s["ev"]["active"]:
            count += 1
    if count >= min_count:
        return (f"DAY-LEVEL FLAG: {count} of {len(slots)} slots are {ratio:.0f}x or more above "
                "typical with neither induction nor ev marked active - a substantial, sustained "
                "unexplained load this day that the reasoning never flagged; review by hand")
    return None


def flag_trend_mismatch(slots, day_kw, typical_kw, recent_profile=None, ev_history=None,
                         induction_history=None):
    """Cross-checks the model's self-reported trend on induction/ev
    against a trend computed independently from the same evidence.
    Flags disagreement rather than overwriting - the model can see things
    this simple heuristic can't (adjacent-slot shape, survey windows), so
    a mismatch is worth a human look, not an automatic correction."""
    band, _ = recent_profile if recent_profile is not None else (None, None)
    for i, s in enumerate(slots):
        for key, history in (("ev", ev_history), ("induction", induction_history)):
            item = s[key]
            if not item["active"] or item.get("trend") not in ("recurring", "new"):
                continue
            att = item["attributed_kw"]
            expected = None
            strongest = (history or {}).get("strongest_kw") or (history or {}).get("median_kw")
            frac_days = (history or {}).get("frac_days", 0)
            if strongest is not None and frac_days and frac_days > 0:
                expected = "recurring" if att <= strongest * 1.15 else "new"
            elif band is not None and pd.notna(band.loc[i, "high"]) and band.loc[i, "n_days"] >= 3:
                expected = "recurring" if att <= float(band.loc[i, "high"]) * 1.15 else "new"
            if expected is not None and expected != item["trend"]:
                s.setdefault("flags", []).append(
                    f"TREND MISMATCH: {key} reported trend={item['trend']!r} but the "
                    f"historical evidence suggests {expected!r} - double-check this call")
    return slots


def disaggregate_day(scno, date, day_kw, eq_rows, store=None, typical_kw=None, recent_profile=None,
                      sanctioned_kw=None, ev_history=None, induction_history=None, detector_reliable=None,
                      boundary_context=None):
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
    for i, s in enumerate(result["slots"]):
        s["_actual_kw"] = float(day_kw[i])  # code-added, not part of the model's schema

    induction_rows = eq_rows[eq_rows.type.isin(["induction_stove", "microwave_oven", "cooktop_other"])]
    induction_ceiling = (float(induction_rows.running_kw.dropna().sum())
                         if not induction_rows.empty and induction_rows.running_kw.notna().any() else None)

    # Reclassification runs FIRST - everything after this checks the
    # corrected ev/induction state, not the model's original (possibly
    # mislabeled) one.
    result["slots"] = reclassify_induction_as_ev(result["slots"], day_kw, ev_history=ev_history)

    result["slots"] = flag_ceilings(result["slots"], induction_ceiling, day_kw, sanctioned_kw=sanctioned_kw,
                                     ev_history=ev_history)
    result["slots"] = flag_ev_duration(result["slots"])
    result["slots"] = flag_induction_duration(result["slots"], window_slots=_parse_windows_to_slots(eq_rows))
    result["slots"] = flag_trend_mismatch(result["slots"], day_kw, typical_kw, recent_profile=recent_profile,
                                           ev_history=ev_history, induction_history=induction_history)
    result["slots"] = flag_boundary_continuity_mismatch(result["slots"], boundary_context, typical_kw=typical_kw)
    result["slots"] = flag_reasoning_window_mismatch(result["slots"], _parse_windows_to_slots(eq_rows))
    result["slots"] = flag_induction_hedge(result["slots"], _parse_windows_to_slots(eq_rows))
    day_warning = flag_unattributed_excess(result["slots"], day_kw, typical_kw)
    result["day_warnings"] = [day_warning] if day_warning else []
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

    mapping = disaggregate_day(scno, date, day.kw.values, eq_rows, typical_kw=typical_kw,
                                recent_profile=recent_profile, sanctioned_kw=sanctioned_kw,
                                ev_history=fc.get("ev_candidate"), induction_history=fc.get("induction_candidate"),
                                detector_reliable=fc.get("detector_reliable"), boundary_context=boundary_context)

    print(f"\n{scno[-6:]}  {date.date()}\n{'='*70}")
    for i, s in enumerate(mapping["slots"]):
        kw = day.kw.values[i]
        parts = []
        for key in ("induction", "ev"):
            item = s[key]
            if item["active"]:
                attributed_kwh = item["attributed_kw"] * 0.5
                parts.append(f"{key} {attributed_kwh:.2f}kWh (conf {item['confidence']:.1f}, {item['trend']})")
        status = ", ".join(parts) if parts else "neither active"
        actual_kwh = kw * 0.5
        wh_imp_equiv = round(kw * 500)
        print(f"\n{s['time']}   actual {actual_kwh:>6.2f} kWh  ({wh_imp_equiv} Wh)   {status}")
        print(f"    reasoning: {s.get('reasoning','')}")
        for flag in s.get("flags", []):
            print(f"    ! {flag}")

    if mapping.get("day_warnings"):
        print(f"\n{'='*70}")
        for w in mapping["day_warnings"]:
            print(f"DAY WARNING: {w}")