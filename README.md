# EV / induction-stove detection pilot

Detects EV-charging and induction-stove usage from 30-minute smart-meter
readings plus a known-equipment survey, for a 10-consumer pilot in
Visakhapatnam / East Godavari. A small reasoning model (Qwen3.5-4B) judges
the ambiguous cases; everything else is deterministic code.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Data files are already in `data/`:
- `consumption_4_months.csv` — raw half-hourly readings, 1 May–31 Aug 2026
- `pilot_equipment_labels.xlsx` — consumers / equipment / labels workbook

## Running the pipeline

```bash
python3 run_all.py
```

This runs, in order:

1. **`loader.py`** — cleans readings (meter-swap fix, bad-day drop, dedup),
   builds each consumer's known-load baseline, subtracts it to get the
   residual. Writes `out/residuals.parquet`.
2. **`heatmaps.py`** — one residual heatmap per consumer, `out/heatmaps/`.
3. **`episodes.py`** — finds EV-like / induction-like / unexplained
   candidate episodes, with a per-consumer calibrated significance
   threshold and a fridge-compressor-cycle check. Prints a summary.
4. **`feature_cards.py`** — compresses each consumer into one small JSON
   card (`out/feature_cards.json`) for the model — no raw readings leave
   this stage, only hashed IDs and summary statistics.

Run each script individually instead of `run_all.py` if you want to inspect
output between steps.

## Per-timestamp appliance mapping (`disaggregate.py`)

A second, separate use of the model: instead of judging one aggregate
verdict per consumer, this maps **every 30-minute reading in a day** to
the known equipment that plausibly explains it.

**Call cadence: one model call per consumer per day (48 slots at once),
not per timestamp.** This isn't a cost shortcut — judging whether one
slot's appliance mix plausibly follows from the previous slot's requires
the model to see both together. A model called on a single isolated
timestamp has no memory of what came before it unless that context is fed
in anyway, which is just the day-level call with extra steps.

Domain rules baked into the prompt (all backed by reference docs in
`rag_store.py`, so they're retrieved and cited like everything else):
- Kitchen appliances (mixer, grinder) essentially never run late at night.
- An AC session, once real, persists at least ~1 hour of elapsed time even
  though the compressor cycles on/off in short bursts within that hour.
  Each compressor burst is its own cycle — it doesn't inherit timing from
  an earlier one.
- Adjacent slots shouldn't show a completely different equipment mix with
  no transitional evidence in the readings.

After the model answers, `flag_duration_violations()` is a code-level
guardrail (same "trust but verify" pattern as `judge.py`'s hard gates): any
equipment run shorter than its own stated minimum duration gets **flagged
in the slot notes, never silently deleted** — the assignment might still
be correct (a fridge cycle caught mid-burst at the start of the day, say),
this just surfaces it for review.

```bash
python3 disaggregate.py <scno> [YYYY-MM-DD]
```
Defaults to the first consumer and first clean day if no arguments given.
Each slot's `unexplained_kw` is where an EV charger or an appliance not on
the survey would show up — this is a finer-grained view of the same
"unexplained" concept `episodes.py` already produces at the statistical
level, now with the model's actual appliance-level reasoning behind it.

**Not yet wired into `feature_cards.py` or `judge.py`** — it currently
runs standalone, one day at a time. Running it across all ~100 days for
all 10 consumers (~1,000 calls) and folding the result into the verdict
pipeline is the natural next step once you've checked its output against
a few real days by eye.

## Running the model step (`judge.py`)

`judge.py` now runs a full RAG + self-reflection pipeline per consumer:

1. **Retrieve** — embed a query built from the card, search a FAISS index
   for the top-3 most relevant chunks (`rag_store.py`).
2. **Draft** — the model produces a verdict grounded only in the card and
   the retrieved chunks, citing which chunk supports each evidence item
   (`%[1]%`, `%[2]%`, ...).
3. **Validate citations** — code checks every `%[n]%` marker two ways: does
   it point at a chunk that was actually retrieved (range check), and does
   the cited text actually resemble the claim (embedding-similarity check)?
   Both catch different failure modes — the second one caught a real bug in
   testing: a claim about an EV charger cited to the fridge-cycling
   reference doc, because the generator defaulted to chunk 1 when
   retrieval hadn't surfaced anything more relevant.
4. **Reflect** — a second model call reviews the draft against the same
   card and chunks, and either approves it or returns a revised verdict.
5. **Hard gates** — the final verdict (post-reflection) is checked in code
   against sanctioned-load feasibility and detector reliability, same as
   before.
6. **Index** — the finished verdict is added to the FAISS store as a new
   case document, so future consumers' retrieval can be compared against
   it. **This is how the knowledge base grows over time** — the more
   verdicts (and eventually field-confirmed labels) accumulate, the more
   precedent future judgments can draw on.

### What's in the retrieval store

`rag_store.py` seeds it with ~10 reference documents on first run: EV
charger classes and their typical kW/duration, how AC cycling differs in
shape from a flat EV plateau, fridge compressor cycling, the sanctioned-load
hard rule, and the "irregular charging schedules are normal" rule. Every
consumer's finished verdict gets added as a new "case" document afterward.

**Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`) is the real
backend and loads automatically on a machine with normal internet access.
If it can't reach the Hub (offline testing), `rag_store.py` falls back to a
local hashing vectorizer automatically, with a clear warning printed — this
fallback has no real semantic understanding and is for testing the
retrieval *logic* only, never for production use.

It works against either:

**A) A local mock (no live model, just to test the plumbing)**

```bash
python3 mock_vllm_server.py        # leave running in one terminal
python3 judge.py                   # in another terminal
```

The mock returns rule-of-thumb verdicts and critiques from the card — it
does **not** run Qwen3.5-4B or do any real reasoning. It exists only to
verify the full loop (retrieval, citation validation, draft, reflection,
hard gates, caching, indexing) end to end, without needing a live endpoint.

**B) A real Qwen3.5-4B, via the HF Inference Providers router (recommended)**

1. Get a Hugging Face token (huggingface.co/settings/tokens) and set up
   billing (huggingface.co/settings/billing) — the router is pay-per-request,
   no idle billing, nothing to deploy.
2. Copy `.env.example` to `.env` — the defaults already point at the router
   with `Qwen/Qwen3.5-4B:featherless-ai`. Fill in your real `HF_TOKEN`.
3. Run `python3 judge.py` — nothing else changes.

**C) A real Qwen3.5-4B, via your own dedicated Inference Endpoint**

See the section below and `run_batch.py` if you'd rather deploy and control
your own hardware instead of using the router.

1. Deploy a dedicated Inference Endpoint running vLLM with
   `Qwen/Qwen3.5-4B` (or point at your own vLLM server — same API). Needs
   a payment method on the Hugging Face account (Inference Endpoints is
   billed separately from the account plan, by the second while running).
2. Copy `.env.example` to `.env` and fill in `HF_TOKEN` and `HF_MODEL_ID`.
3. Either:
   - **Manual:** paste the endpoint's URL into `HF_ENDPOINT_URL` and run
     `python3 judge.py` directly — you're responsible for pausing the
     endpoint afterward in the HF console.
   - **Automatic (recommended):** fill in `HF_ENDPOINT_NAME` and
     `HF_NAMESPACE` instead (from the endpoint's console URL) and run
     `python3 run_batch.py` — it resumes the endpoint if paused, waits
     until it's ready, runs `feature_cards.py` + `judge.py`, then pauses
     the endpoint again automatically, so a run never leaves a billed GPU
     running by accident.

Verify the non-thinking-mode flag name (`ENABLE_THINKING` in
`judge_config.py`, sent as `chat_template_kwargs.enable_thinking`) against
Qwen3.5's actual vLLM serving docs before trusting it in production — this
convention comes from the Qwen3 family and hasn't been confirmed against a
live Qwen3.5 endpoint from this environment.

Output: `out/verdicts.json`, one EV/induction verdict per consumer, plus a
`hard_gate_notes` field showing any place the model's answer was corrected
against sanctioned-load feasibility or detector reliability.

## `injection_test.py`

Plants synthetic EV (flat / tapering / start-stop shapes) and induction
events into each consumer's real residual and measures how often the
detector finds them, plus the false-alarm rate on real, unmodified data.
Run it any time thresholds change, to check nothing broke.

```bash
python3 injection_test.py
```

## File guide

| File | Purpose |
|---|---|
| `config.py` | Data paths, excluded consumers/days, meter-swap fix, duty-cycle defaults |
| `loader.py` | Read + clean readings, build the calibrated residual |
| `episodes.py` | Episode detection: EV-like / induction-like / miscellaneous, fridge check |
| `heatmaps.py` | Residual heatmap PNGs |
| `injection_test.py` | Synthetic-event recall / false-alarm testing |
| `feature_cards.py` | Per-consumer JSON card for the model |
| `disaggregate.py` | Per-timestamp appliance mapping, one day at a time (standalone, not yet wired into the card/verdict flow) |
| `rag_store.py` | FAISS index: reference knowledge + growing case history |
| `judge_config.py` | Model endpoint + RAG/reflection config — the file to edit for real deployment |
| `judge.py` | Retrieval → draft → citation validation → reflection → hard gates → indexing |
| `mock_vllm_server.py` | Local stand-in for the model API, for testing without a live endpoint |
| `run_batch.py` | Only needed for a self-deployed dedicated endpoint (starts/pauses it automatically) |

## Known limitations (carried over from the pilot analysis)

- Small EV chargers (2-wheeler class, ~1 kW) and induction-stove sessions
  are largely undetectable at 30-minute resolution — confirmed by
  `injection_test.py` across all 10 consumers.
- Intermittent/start-stop EV charging is caught far less often (12–48%
  recall) than steady charging (36–100% at 3.3–7 kW).
- 3 of the 10 consumers (`397660`, `397669`, `406289`) have day-to-day
  variability high enough that `episodes.py` flags their detector as
  unreliable even at the strictest calibrated threshold — their candidate
  counts should be treated as weaker evidence, not a clean signal. One of
  them (`406289`) has the strongest single EV-like episode in the whole
  dataset (flat, 8h, 8.4 kW) despite the noisy aggregate.
