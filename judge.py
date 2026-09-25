"""Step 6: RAG-grounded verdict generation with a self-reflection loop.

Flow per consumer:
  1. Retrieve   - embed a query built from the card, search the FAISS store
                  (reference knowledge + past confirmed cases), get top-k chunks.
  2. Draft      - model produces a verdict, grounded ONLY in the card and the
                  retrieved chunks, citing which chunk(s) support each claim.
  3. Validate   - code checks every citation marker actually points at a
                  real retrieved chunk (a citation to nothing is dropped -
                  hallucinated grounding, not evidence).
  4. Reflect    - a second model call reviews the draft against the same
                  card + chunks and either approves it or returns a revision.
  5. Hard gates - the final verdict (post-reflection) is checked against
                  sanctioned-load feasibility and detector reliability in
                  code, same as before - the model's answer is never
                  trusted as final without this check.
  6. Index      - the finished verdict is added to the RAG store as a new
                  case document, so future consumers' retrieval can compare
                  against it. This is how the store grows over time.

The model is a judge and explainer, not a detector - it never sees raw
readings, only the card and retrieved text.
"""
import json, hashlib, time, os, re
import jsonschema
from openai import OpenAI
from judge_config import (HF_ENDPOINT_URL, HF_TOKEN, MODEL_ID, PROMPT_VERSION,
                           ENABLE_THINKING, TEMPERATURE, MAX_TOKENS, TIMEOUT_S,
                           RETRIES, CACHE_PATH, RAG_TOP_K, SELF_REFLECT)
from config import OUT_PATH
from rag_store import RagStore, seed_reference_docs, build_retrieval_query, format_search_results, index_verdict_as_document

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "ev": {
            "type": "object",
            "properties": {
                "verdict": {"enum": ["yes", "possible", "no", "insufficient_data"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "likely_type": {"enum": ["2W", "e_rickshaw", "4W_slow", "4W_fast", "unclear", "none"]},
                "schedule_summary": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            },
            "required": ["verdict", "confidence", "likely_type", "evidence"],
        },
        "induction": {
            "type": "object",
            "properties": {
                "verdict": {"enum": ["yes", "possible", "no", "insufficient_data"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            },
            "required": ["verdict", "confidence", "evidence"],
        },
        "unexplained_note": {"type": "string"},
    },
    "required": ["ev", "induction"],
}

CRITIQUE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"enum": ["approve", "revise"]},
        "reflection_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "revised_verdict": {"anyOf": [VERDICT_SCHEMA, {"type": "null"}]},
    },
    "required": ["action", "reflection_notes"],
}

# --- System prompt, following the RAG prompting template: persona, a
# "Model Instructions:" section, the explicit hallucination restriction,
# and the %[n]% citation convention -------------------------------------

RAG_PERSONA = """You are a household energy-usage analyst reviewing ONE consumer's \
electricity summary to judge whether they likely have an EV charger and how their \
induction/microwave cooktop shows up in the data. You have access to search results \
(reference knowledge about appliance signatures and past similar cases) and the \
consumer's data card. Your job is to answer using only information from the card and \
the search results."""

MODEL_INSTRUCTIONS = """Model Instructions:
- The card gives you: sanctioned load, known appliances (from a survey), whether the
  cooktop is survey-confirmed (induction_confirmed), whether the event detector is
  reliable for this household (detector_reliable), the smallest steady EV charger this
  household's data could even reveal (min_detectable_steady_ev_kw), and up to three
  candidate groups (ev_candidate, induction_candidate, unexplained_candidate), each
  reporting both a median (typical case) and the single strongest episode found.
- Weight the strongest episode heavily when it disagrees with the median - a mix of
  many weak candidates and one very clean, large, sustained block will show a
  misleading small median. A low cleanest_flatness_cv (very flat) and a long
  strongest_duration_h are strong EV-like signal even if frac_days is low.
- A real EV owner does not necessarily charge on a fixed daily schedule - charging
  every 2-3 days is normal. Do not penalize low recurrence on its own.
- If detector_reliable is false, cap confidence accordingly and say why in evidence.
- If min_detectable_steady_ev_kw is close to or above typical charger sizes and no
  candidate was found, answer "insufficient_data" rather than "no" - the data
  genuinely couldn't have seen it.
- Respect the hard rule from the search results: a charger's kW must be physically
  plausible given sanctioned_kw.
- Make sure to always add a citation to each evidence item using markers like %[1]%,
  %[2]%, %[3]%, etc. for the corresponding search-result passage that supports it. Use
  a citation only when a search result actually supports the point being made.
- DO NOT USE INFORMATION THAT IS NOT IN THE CARD OR THE SEARCH RESULTS!
- Never invent evidence. Keep each evidence string under 25 words including its citation."""

SYSTEM_DRAFT = RAG_PERSONA + "\n\n" + MODEL_INSTRUCTIONS

SYSTEM_CRITIQUE = """You are reviewing a DRAFT verdict against the same card and search \
results it was given, checking for mistakes before it's finalized.

Model Instructions:
- Check: does each citation marker (%[n]%) in the draft's evidence actually match a
  real search-result passage that supports the claim? A citation to a passage that
  doesn't support the point is a problem.
- Check: did the draft weight the strongest episode appropriately, or did it get
  fooled by a diluted median?
- Check: is the verdict's kW plausible against sanctioned_kw (the hard rule in the
  search results)?
- Check: if detector_reliable is false, is confidence appropriately capped?
- Check: did the draft penalize low recurrence when it shouldn't have (irregular
  schedules are normal for real EV owners)?
- If everything holds up, action="approve" and revised_verdict=null.
- If something is wrong, action="revise" and provide a corrected revised_verdict in
  the exact same schema as the draft.
- DO NOT USE INFORMATION THAT IS NOT IN THE CARD OR THE SEARCH RESULTS!
- List up to 4 short reflection_notes explaining what you checked and any changes."""


def _client():
    return OpenAI(base_url=HF_ENDPOINT_URL.rstrip("/"), api_key=HF_TOKEN, timeout=TIMEOUT_S)

def _call(system, user, schema, schema_name):
    client = _client()
    last_err = None
    for attempt in range(RETRIES):
        try:
            r = client.chat.completions.create(
                model=MODEL_ID, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body={"chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}},
                response_format={"type": "json_schema",
                                  "json_schema": {"name": schema_name, "schema": schema, "strict": True}},
            )
            raw = json.loads(r.choices[0].message.content)
            jsonschema.validate(raw, schema)
            return raw
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{schema_name} call failed after {RETRIES} attempts: {last_err}")


CITATION_RE = re.compile(r"%\[(\d+)\]%")

def validate_citations(verdict, chunks, sim_floor=0.15):
    """Two checks on every citation marker, not just one:
      1. Range check - does %[n]% even point at a chunk that was retrieved?
         Catches a hallucinated citation (pointing at nothing).
      2. Similarity check - does the cited chunk's text actually resemble
         the claim being made? Catches a MISMATCHED citation (a real chunk
         number, but the wrong one) - the failure mode a range check alone
         can't see, and the one that slipped past a rule-based critique
         mock in testing: a claim about an EV charger cited to the
         fridge-cycling reference doc, because retrieval hadn't surfaced
         the right chunk and the generator defaulted to chunk 1 anyway.
      This is a coarse, code-level backstop - it flags a claim/citation
      pair whose embeddings are unusually dissimilar, using the same
      embedder as retrieval. It's not a substitute for the model's own
      reading-comprehension check in the critique step; it catches only
      gross mismatches, not subtle ones."""
    from rag_store import embed_texts
    notes = []
    n_chunks = len(chunks)
    chunk_texts = {i + 1: c["text"] for i, c in enumerate(chunks)}
    for section in ("ev", "induction"):
        ev_list = verdict.get(section, {}).get("evidence", [])
        cleaned = []
        for item in ev_list:
            cited = [int(m) for m in CITATION_RE.findall(item)]
            out_of_range = [c for c in cited if not (1 <= c <= n_chunks)]
            if out_of_range:
                notes.append(f"Dropped invalid citation(s) {out_of_range} in {section} evidence: {item!r}")
                item = CITATION_RE.sub("", item).strip()
                cited = [c for c in cited if c not in out_of_range]
            if cited:
                claim_text = CITATION_RE.sub("", item).strip()
                vecs = embed_texts([claim_text] + [chunk_texts[c] for c in cited])
                sims = vecs[0] @ vecs[1:].T
                if float(sims.max()) < sim_floor:
                    notes.append(f"Citation {cited} in {section} evidence looks mismatched "
                                 f"(low similarity to cited text): {item!r}")
            cleaned.append(item)
        verdict[section]["evidence"] = cleaned
    if notes:
        verdict.setdefault("citation_notes", []).extend(notes)
    return verdict


def apply_hard_gates(card, verdict):
    """The model's verdict is checked against physics, not trusted as
    written. A verdict that implies a charger too big for the sanctioned
    load is downgraded in code, with the override recorded so it's auditable."""
    notes = []
    ev = verdict.get("ev", {})
    kw_by_type = {"2W": 1.0, "e_rickshaw": 1.5, "4W_slow": 3.6, "4W_fast": 7.6}
    implied_kw = kw_by_type.get(ev.get("likely_type"))
    if implied_kw and card["sanctioned_kw"] < implied_kw:
        if ev.get("verdict") in ("yes", "possible"):
            notes.append(f"HARD GATE: {ev.get('likely_type')} charger ({implied_kw}kW) "
                         f"exceeds sanctioned load ({card['sanctioned_kw']}kW) - downgraded")
            ev["verdict"] = "no"
            ev["confidence"] = min(ev.get("confidence", 0), 0.1)
    if not card["detector_reliable"] and ev.get("confidence", 0) > 0.6:
        notes.append("HARD GATE: detector_reliable=false - confidence capped at 0.6")
        ev["confidence"] = 0.6
    verdict["hard_gate_notes"] = notes
    return verdict


def card_hash(card):
    return hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()[:16]

def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}

def save_cache(cache):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def judge(card, store=None):
    store = store or RagStore()
    cache = load_cache()
    key = f"{card['consumer_id']}:{card_hash(card)}:{MODEL_ID}:{PROMPT_VERSION}"
    if key in cache:
        return cache[key], True  # (verdict, was_cached)

    # 1. Retrieve
    query = build_retrieval_query(card)
    chunks = store.search(query, k=RAG_TOP_K)
    search_results_text = format_search_results(chunks) if chunks else "(no results found)"
    user_msg = f"{json.dumps(card)}\nResource: Search Results: {search_results_text}"

    # 2. Draft
    draft = _call(SYSTEM_DRAFT, user_msg, VERDICT_SCHEMA, "verdict")

    # 3. Validate citations against the actual retrieved chunks
    draft = validate_citations(draft, chunks)

    # 4. Reflect
    reflection_notes = []
    final = draft
    if SELF_REFLECT:
        critique_user = user_msg + f"\n\nDRAFT VERDICT TO REVIEW:\n{json.dumps(draft)}"
        critique = _call(SYSTEM_CRITIQUE, critique_user, CRITIQUE_SCHEMA, "critique")
        reflection_notes = critique.get("reflection_notes", [])
        if critique.get("action") == "revise" and critique.get("revised_verdict"):
            final = validate_citations(critique["revised_verdict"], chunks)

    # 5. Hard gates on the FINAL verdict, post-reflection
    final = apply_hard_gates(card, final)
    final["reflection_notes"] = reflection_notes
    final["retrieved_chunks"] = [{"n": i+1, "source": c["source"], "text": c["text"]}
                                  for i, c in enumerate(chunks)]

    cache[key] = final
    save_cache(cache)

    # 6. Index this verdict as a new case for future retrieval
    index_verdict_as_document(card["consumer_id"], card, final)

    return final, False


if __name__ == "__main__":
    seed_reference_docs()
    store = RagStore()
    with open(os.path.join(OUT_PATH, "feature_cards.json")) as f:
        cards = json.load(f)
    results = {}
    for scno, card in cards.items():
        try:
            verdict, cached = judge(card, store=store)
        except Exception as e:
            print(f"{card['consumer_id']}: FAILED - {e}")
            results[scno] = {"error": str(e), "consumer_id": card["consumer_id"]}
            continue
        results[scno] = verdict
        tag = "(cached)" if cached else ""
        print(f"{card['consumer_id']} {tag}: EV={verdict['ev']['verdict']} "
              f"({verdict['ev']['confidence']:.2f}, {verdict['ev']['likely_type']})  "
              f"induction={verdict['induction']['verdict']} ({verdict['induction']['confidence']:.2f})")
    with open(os.path.join(OUT_PATH, "verdicts.json"), "w") as f:
        json.dump(results, f, indent=2)
