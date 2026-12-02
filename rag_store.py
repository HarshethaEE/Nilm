"""FAISS-backed retrieval store.

Two kinds of documents get indexed:
  1. Reference knowledge (seeded once) - charger/appliance signatures,
     detection methodology, the hard-gate rules. Static.
  2. Case documents - added automatically after each consumer gets a final
     verdict (judge.py calls index_verdict_as_document). This is how the
     store grows over time: once a few consumers are confirmed as EV
     owners (via field check), their cards+verdicts become retrievable
     precedent for judging the NEXT ambiguous consumer - "here's a past
     case that looked like this one, and here's what it turned out to be."

Embeddings: sentence-transformers (all-MiniLM-L6-v2) is the real backend,
used automatically whenever it can reach the Hub. If it can't (offline
environment, no network to huggingface.co), this falls back to a
deterministic local hashing vectorizer so the RETRIEVAL LOGIC can still be
built and tested - but the fallback is lower quality (no real semantic
understanding, just hashed term overlap) and a warning prints once so
nobody mistakes it for the real thing. On a normal machine with internet
access, sentence-transformers loads fine and the fallback never triggers.
"""
import os, json, re, warnings
import numpy as np
import faiss
from config import OUT_PATH
from judge_config import LLM_PROVIDER, MODEL_ID, PROMPT_VERSION

RAG_NAMESPACE = re.sub(
    r"[^A-Za-z0-9._-]+", "_", f"{LLM_PROVIDER}-{MODEL_ID}-{PROMPT_VERSION}"
)
INDEX_DIR = os.path.join(OUT_PATH, "rag_index", RAG_NAMESPACE)
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "meta.json")
EMBED_DIM = 384  # matches all-MiniLM-L6-v2's output size

_embedder = None
_embedder_kind = None

def _load_embedder():
    global _embedder, _embedder_kind
    if _embedder is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        _embedder_kind = "sentence-transformers"
    except Exception as e:
        warnings.warn(
            f"sentence-transformers unavailable ({e!r}) - falling back to a local "
            "hashing vectorizer for embeddings. This is a TEST-ONLY substitute: it "
            "has no real semantic understanding, just hashed term overlap. On a "
            "machine with normal internet access, sentence-transformers loads "
            "automatically and this fallback never triggers."
        )
        from sklearn.feature_extraction.text import HashingVectorizer
        _embedder = HashingVectorizer(n_features=EMBED_DIM, alternate_sign=False, norm=None)
        _embedder_kind = "hashing-fallback"

def embed_texts(texts):
    _load_embedder()
    if _embedder_kind == "sentence-transformers":
        vecs = _embedder.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")
    else:
        vecs = _embedder.transform(texts).toarray().astype("float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return vecs / norms

class RagStore:
    def __init__(self):
        os.makedirs(INDEX_DIR, exist_ok=True)
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(META_PATH) as f:
                self.meta = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(EMBED_DIM)
            self.meta = []

    def _save(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "w") as f:
            json.dump(self.meta, f, indent=2)

    def add_documents(self, docs):
        """docs: list of {"text": str, "source": str, "meta": dict}"""
        if not docs:
            return
        vecs = embed_texts([d["text"] for d in docs])
        self.index.add(vecs)
        self.meta.extend(docs)
        self._save()

    def search(self, query_text, k=3):
        if self.index.ntotal == 0:
            return []
        qvec = embed_texts([query_text])
        k = min(k, self.index.ntotal)
        scores, idx = self.index.search(qvec, k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            doc = dict(self.meta[i])
            doc["score"] = float(score)
            results.append(doc)
        return results

    def is_empty(self):
        return self.index.ntotal == 0

REFERENCE_DOCS = [
    {"text": "2-wheeler EV charger: 0.3-1.0 kW draw, 3-6 hour charging sessions, "
             "typically evening or overnight. Smallest and hardest charger class to "
             "detect at 30-minute meter resolution - often falls below the noise "
             "floor of a household's other appliances.",
     "source": "reference", "meta": {"topic": "ev_2w"}},
    {"text": "E-rickshaw charger: 0.8-1.5 kW draw, 6-10 hour sessions, almost always "
             "overnight. Similar detectability challenge to 2-wheeler chargers.",
     "source": "reference", "meta": {"topic": "ev_erickshaw"}},
    {"text": "4-wheeler slow/AC charger: 3.0-3.6 kW draw, 6-10 hour sessions. This is "
             "the most reliably detectable EV charger class at 30-minute resolution - "
             "steady draw well above typical household noise.",
     "source": "reference", "meta": {"topic": "ev_4w_slow"}},
    {"text": "4-wheeler fast/wallbox charger: 6.3-7.6 kW draw, 4-8 hour sessions. Very "
             "reliably detectable, but check it's physically plausible against the "
             "household's sanctioned load before accepting it.",
     "source": "reference", "meta": {"topic": "ev_4w_fast"}},
    {"text": "Induction stove / microwave sessions are typically 10-45 minutes, "
             "1-3.6 kW, occurring at meal times (morning, midday, evening). At "
             "30-minute meter resolution a single session often averages out to "
             "well under 1 kW over the interval, making it very hard to isolate from "
             "background noise even when confirmed present by survey.",
     "source": "reference", "meta": {"topic": "induction"}},
    {"text": "Air-conditioner compressor cycling produces a ramp-up/ramp-down shape "
             "over 1-4 hours as it responds to temperature, NOT a flat, constant "
             "draw. A genuinely flat plateau lasting many hours (low coefficient of "
             "variation) is a stronger signal for a constant-draw device like an EV "
             "charger than for AC.",
     "source": "reference", "meta": {"topic": "ac_shape"}},
    {"text": "Refrigerator compressors cycle roughly 4 times a day, each 'on' period "
             "lasting around 1-3 hours depending on duty cycle. A candidate episode "
             "whose average kW closely matches a household's known fridge rating AND "
             "whose duration falls in that 1-3 hour range should be treated as a "
             "possible fridge cycle, not an EV or induction event.",
     "source": "reference", "meta": {"topic": "fridge_cycling"}},
    {"text": "Hard rule: a charger's power draw must be physically plausible given "
             "the household's sanctioned load. A charger cannot need more power than "
             "roughly the sanctioned load minus the household's other simultaneous "
             "known equipment draw. A verdict that violates this should be "
             "downgraded regardless of how clean the observed pattern looked.",
     "source": "reference", "meta": {"topic": "hard_gate_rule"}},
    {"text": "Real EV owners do not necessarily charge on a fixed daily schedule - "
             "charging every 2-3 days, or only after longer trips, is normal "
             "behavior. Low recurrence frequency alone should not be read as weak "
             "evidence; judge the shape and magnitude of the strongest episode "
             "found, not just how many days out of the total it appeared on.",
     "source": "reference", "meta": {"topic": "irregular_schedule"}},
    {"text": "When a household's detector is flagged unreliable (its day-to-day "
             "variability stays high even at the strictest significance threshold), "
             "treat any candidate counts as weaker evidence and cap confidence "
             "accordingly - but do not discard the household's strongest single "
             "episode, which can still be meaningful even when the aggregate "
             "candidate rate is noisy.",
     "source": "reference", "meta": {"topic": "detector_reliability"}},
    {"text": "Small kitchen appliances (mixer, grinder, blender) are used almost "
             "exclusively during meal preparation - morning, midday, and evening "
             "windows. A mixer or grinder appearing to run late at night (roughly "
             "11pm-5am) is physically implausible for a household and should be "
             "flagged as suspect rather than accepted at face value.",
     "source": "reference", "meta": {"topic": "kitchen_appliance_timing"}},
    {"text": "Washing machines run in a single session of roughly 30-90 minutes, "
             "almost always during daytime hours, rarely overnight.",
     "source": "reference", "meta": {"topic": "washing_machine_timing"}},
    {"text": "An AC session, once genuinely started, persists for at least about "
             "an hour of elapsed time even though the compressor itself cycles on "
             "and off in short bursts within that hour. Each compressor on-burst "
             "is its own cycle and does not extend or inherit timing from an "
             "earlier cycle - but a brief gap of a few minutes between bursts does "
             "not mean the AC session has ended, only a gap of 30-45+ minutes with "
             "no elevated draw does.",
     "source": "reference", "meta": {"topic": "ac_session_continuity"}},
    {"text": "Appliance usage does not change abruptly between adjacent 30-minute "
             "meter readings without a real reason in the data. If one half-hour "
             "shows equipment X running and the next half-hour shows a completely "
             "different set of equipment with no transitional evidence, treat the "
             "second assignment with suspicion - real households transition "
             "gradually (something turns off, something else turns on), not all "
             "at once for no reason.",
     "source": "reference", "meta": {"topic": "temporal_continuity"}},
]

def seed_reference_docs(force=False):
    store = RagStore()
    if store.is_empty() or force:
        store.add_documents(REFERENCE_DOCS)
        print(f"seeded {len(REFERENCE_DOCS)} reference documents into the RAG index")
    return store

def build_retrieval_query(card):
    """Compose a short text query from a feature card's key fields - this is
    what gets embedded and searched against, not the raw JSON."""
    parts = [f"sanctioned load {card['sanctioned_kw']} kW"]
    eq_types = sorted(set(e["type"] for e in card.get("known_equipment", [])))
    if eq_types:
        parts.append("known equipment: " + ", ".join(eq_types))
    ev = card.get("ev_candidate")
    if ev:
        parts.append(f"EV candidate strongest episode {ev.get('strongest_kw')} kW, "
                      f"{ev.get('strongest_duration_h')}h, flatness {ev.get('cleanest_flatness_cv')}, "
                      f"recurring {ev.get('frac_days', 0):.0%} of days")
    ind = card.get("induction_candidate")
    if ind:
        parts.append(f"induction candidate {ind.get('median_kw')} kW, {ind.get('median_duration_h')}h")
    if not card.get("detector_reliable", True):
        parts.append("detector flagged unreliable for this household")
    return ". ".join(parts)

def format_search_results(chunks):
    return "\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(chunks))

def index_verdict_as_document(scno_hash, card, verdict):
    """After a final verdict is produced, add it as a retrievable case for
    future consumers to be compared against - this is how the store grows,
    per the design goal: more to retrieve as more predictions get made."""
    ev = verdict.get("ev", {})
    text = (f"Case {scno_hash}: sanctioned load {card['sanctioned_kw']} kW. "
            f"EV verdict: {ev.get('verdict')} (confidence {ev.get('confidence')}, "
            f"type {ev.get('likely_type')}). ")
    if card.get("ev_candidate"):
        c = card["ev_candidate"]
        text += (f"Strongest episode: {c.get('strongest_kw')} kW for "
                  f"{c.get('strongest_duration_h')}h, flatness {c.get('cleanest_flatness_cv')}, "
                  f"on {c.get('frac_days', 0):.0%} of observed days. ")
    text += " ".join(ev.get("evidence", []))
    store = RagStore()
    store.add_documents([{"text": text, "source": "case",
                           "meta": {"consumer_id": scno_hash, "ev_verdict": ev.get("verdict")}}])
