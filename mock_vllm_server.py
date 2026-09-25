"""A tiny stand-in for a vLLM/HF-router OpenAI-compatible chat-completions
endpoint - NOT real Qwen3.5-4B reasoning. Exists only to prove judge.py's
retrieval-augmented prompting, citation handling, self-reflection loop,
hard-gate override, and caching all work end to end, since this sandbox
can't reach a live model endpoint. Rule-based, not a substitute for the
real model's judgment.
"""
import json, re, random
from flask import Flask, request, jsonify

app = Flask(__name__)
CITATION_RE = re.compile(r"^\[(\d+)\]")

def parse_request(body):
    user_msg = next(m["content"] for m in body["messages"] if m["role"] == "user")
    is_critique = "DRAFT VERDICT TO REVIEW:" in user_msg
    if is_critique:
        card_json, rest = user_msg.split("\nResource: Search Results:", 1)
        search_part, draft_part = rest.split("\nDRAFT VERDICT TO REVIEW:\n", 1)
        card = json.loads(card_json)
        draft = json.loads(draft_part)
        return "critique", card, search_part.strip(), draft
    card_json, search_part = user_msg.split("\nResource: Search Results:", 1)
    card = json.loads(card_json)
    kind = "day_mapping" if "readings" in card else "draft"
    return kind, card, search_part.strip(), None

def fake_day_mapping(card):
    """Crude structural stand-in for disaggregate.py's day-mapping call -
    not real reasoning, just enough to prove the schema (including the
    required reasoning field), the call, and the duration-flag guardrail
    all work end to end."""
    eq_types = [e["type"] for e in card.get("equipment", [])]
    windows_by_type = {e["type"]: e.get("survey_confirmed_windows", []) for e in card.get("equipment", [])}
    slots = []
    for r in card["readings"]:
        kw, typ = r["kw"], r.get("typical_kw_this_slot")
        active, reasons = [], []
        if "fridge" in eq_types and kw > 0.1:
            active.append({"type": "fridge", "confidence": 0.5})
            reasons.append("baseline fridge draw")
        if "ac" in eq_types and kw > 1.5:
            active.append({"type": "ac", "confidence": 0.6})
            reasons.append("elevated well above typical" if typ and kw > typ * 1.5 else "elevated reading")
        explained = sum(0.15 if a["type"] == "fridge" else 1.2 for a in active)
        unexplained = round(max(kw - explained, 0), 2)
        if not reasons:
            reasons.append("matches this household's normal baseline for this time" if typ else "low reading")
        slots.append({"time": r["time"], "active_equipment": active,
                       "unexplained_kw": unexplained, "reasoning": "; ".join(reasons)})
    return {"slots": slots}

def find_chunk_num(search_text, keyword):
    for line in search_text.split("\n"):
        m = CITATION_RE.match(line.strip())
        if m and keyword.lower() in line.lower():
            return int(m.group(1))
    return None

def fake_draft(card, search_text):
    ev_cand = card.get("ev_candidate")
    reliable = card.get("detector_reliable", True)
    if not ev_cand:
        ev = {"verdict": "no", "confidence": 0.7, "likely_type": "none",
              "schedule_summary": "", "evidence": ["No EV-shaped candidate found in the card."]}
    else:
        kw = ev_cand.get("strongest_kw", ev_cand.get("median_kw", 3.3))
        flat = ev_cand.get("cleanest_flatness_cv")
        long_clean = flat is not None and flat < 0.15 and ev_cand.get("strongest_duration_h", 0) >= 6
        likely_type = "4W_fast" if kw > 6 else ("4W_slow" if (kw > 2.5 or long_clean) else "2W")
        conf = (0.85 if long_clean else 0.6) if reliable else (0.65 if long_clean else 0.45)
        cn = find_chunk_num(search_text, "4-wheeler slow" if likely_type == "4W_slow" else
                             ("4-wheeler fast" if likely_type == "4W_fast" else "2-wheeler")) or 1
        rel_cn = find_chunk_num(search_text, "unreliable") if not reliable else None
        ev1 = f"Strongest episode {kw}kW for {ev_cand.get('strongest_duration_h')}h, flatness {flat} %[{cn}]%"
        ev2 = (f"Detector unreliable for this household, confidence capped %[{rel_cn}]%" if rel_cn
               else "Very flat and sustained - consistent with steady EV charging")
        ev = {"verdict": "possible", "confidence": conf, "likely_type": likely_type,
              "schedule_summary": f"~{ev_cand.get('median_start_hr')}h start, "
                                   f"{ev_cand.get('median_duration_h')}h typical duration, "
                                   f"{ev_cand.get('frac_days',0):.0%} of days",
              "evidence": [ev1, ev2]}
    ind_cand = card.get("induction_candidate")
    ind_cn = find_chunk_num(search_text, "induction stove") or 1
    if card.get("induction_confirmed") and ind_cand:
        induction = {"verdict": "yes", "confidence": 0.8,
                     "evidence": [f"Survey-confirmed cooktop; short bursts also found %[{ind_cn}]%"]}
    elif card.get("induction_confirmed"):
        induction = {"verdict": "yes", "confidence": 0.6,
                     "evidence": [f"Survey-confirmed; session too brief to isolate at 30-min resolution %[{ind_cn}]%"]}
    else:
        induction = {"verdict": "insufficient_data", "confidence": 0.3, "evidence": ["No survey confirmation found"]}
    return {"ev": ev, "induction": induction,
            "unexplained_note": (f"{card['unexplained_candidate'].get('frac_days',0):.0%} of days show "
                                  f"unexplained load - check other appliances")
                                  if card.get("unexplained_candidate") else ""}

def fake_critique(card, search_text, draft):
    # Simple mock policy: approve unless the draft has an obviously bad
    # citation (number beyond how many chunks were actually given) or a
    # kw/sanctioned mismatch the draft itself should have caught.
    n_chunks = len(re.findall(r"^\[\d+\]", search_text, re.M))
    bad_citation = False
    for section in ("ev", "induction"):
        for item in draft.get(section, {}).get("evidence", []):
            for m in re.findall(r"%\[(\d+)\]%", item):
                if int(m) > n_chunks:
                    bad_citation = True
    if bad_citation:
        fixed = json.loads(json.dumps(draft))  # deep copy
        for section in ("ev", "induction"):
            fixed[section]["evidence"] = [re.sub(r"%\[\d+\]%", "", e).strip()
                                           for e in fixed[section]["evidence"]]
        return {"action": "revise",
                "reflection_notes": ["Found a citation number beyond the retrieved chunk count - stripped it."],
                "revised_verdict": fixed}
    return {"action": "approve",
            "reflection_notes": ["Citations check out against search results.",
                                  "Strongest-episode weighting looks reasonable.",
                                  "kW plausible against sanctioned load."],
            "revised_verdict": None}

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    body = request.get_json()
    if random.random() < 0.1:  # occasionally simulate a transient failure, to exercise retries
        return jsonify({"error": "simulated transient failure"}), 503
    kind, card, search_text, draft = parse_request(body)
    if kind == "draft":
        content = fake_draft(card, search_text)
    elif kind == "day_mapping":
        content = fake_day_mapping(card)
    else:
        content = fake_critique(card, search_text, draft)
    return jsonify({
        "id": "mock-1", "object": "chat.completion", "model": "mock-qwen3.5-4b",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": json.dumps(content)}}],
    })

if __name__ == "__main__":
    app.run(port=8811)