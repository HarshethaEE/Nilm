# EV / induction-stove detection pilot

Detects EV-charging and induction-stove usage from 30-minute smart-meter
readings plus a known-equipment survey, for a 10-consumer pilot in
Visakhapatnam / East Godavari. Deterministic detectors and guardrails retain
the appliance-specific schedule and physical constraints; Qwen3 Coder 480B
A35B on Amazon Bedrock judges ambiguous cases through the AWS SDK for Python
(Boto3), directly. No LiteLLM gateway or Docker setup is required.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Data files are already in `data/`:
- `consumption_4_months.csv` — raw half-hourly readings, 1 May–31 Aug 2026
- `pilot_equipment_labels.xlsx` — consumers / equipment / labels workbook

## Direct Amazon Bedrock setup

The application calls Bedrock's Converse API with Boto3, using model
`qwen.qwen3-coder-480b-a35b-v1:0` in `ap-south-1`. It reads configuration
from the ignored project `.env` file. No LiteLLM, Docker, AWS access-key,
secret-key, or session-token fields are needed.

The project `.env` is configured with the model, region, and a **$5 rolling
30-day local usage cap**. Enter a newly rotated Bedrock API key in
`AWS_BEARER_TOKEN_BEDROCK`; do not reuse a key previously shared in chat.
Bedrock recognizes this environment variable for Boto3 authentication.
Verify that the configured rates ($0.53 per million input tokens and $2.12
per million output tokens) match your active Bedrock pricing tier.

The local cap is enforced by a SQLite usage ledger at
`out/bedrock_budget.sqlite3`. It reserves enough budget for the configured
maximum output and retries before a call, then settles the reservation using
Bedrock's reported token usage. An interrupted request can leave a
conservative reservation in the ledger until it ages out of the 30-day
window. This cap only covers requests made through this project's code; set
an AWS-side budget or billing alert as a separate safeguard.

EV is treated as a last resort. The actual slot reading must be at least
1.8 times (80% above) that consumer's same-time typical baseline, and the
remaining shape/duration guardrails must also support EV. If the baseline is
missing or zero, the slot is not labeled EV. Below the threshold the
surveyed-equipment, induction, and AC logic applies; any remaining energy
stays unexplained rather than being assigned to EV.

For AC, the pipeline also checks the residual after supported target labels
and surveyed ordinary equipment have been accounted for. A run of at least
two consecutive slots with enough remaining load to plausibly fit surveyed AC
can receive a low-confidence AC estimate before the automatic EV-window
fallback. This is a plausibility estimate, not confirmation; it is capped at
the surveyed AC capacity, and any excess stays unexplained. A reading near
the typical baseline does not by itself rule AC out because recurring AC may
already be part of that baseline. The batch runner also checks prior
successful mappings from the preceding seven days; repeated AC detections at
the same time modestly raise confidence. Very long unexplained runs (over
eight hours) are left unassigned by this fallback because they are too
ambiguous to call AC from meter load alone.

On Windows PowerShell, edit `.env` in the project folder and paste the new
Bedrock key after `AWS_BEARER_TOKEN_BEDROCK=`. Then run the smoke test:

```powershell
python test.py
```

For one consumer on one day, run exactly one consumer-day mapping (one
Bedrock request, containing that day's 48 half-hour readings):

```powershell
python batch_predict.py 2026-08-25 2026-08-25 --scnos <SCNO> --out results/qwen3-coder-480b-a35b-ev-last-resort
```

Replace `<SCNO>` with the consumer's full ID and the example date with a day
in the dataset (2026-05-01 through 2026-08-31) that has 48 clean readings.
The result is written to
`results/qwen3-coder-480b-a35b-ev-last-resort/<SCNO>.json`. A successful existing
consumer-day in that output folder is skipped; use another `--out` folder
to deliberately run it again.

For the June-July Pilot 41 dataset, `batch_predict.py` routes listed SCNOs
through `selected_UKSCNO_MSNS.csv` and the domestic-services workbook. The
currently resolvable set has 26 consumers; 14 meter serials have no usable
crosswalk. The first domestic-services row is used where a UKSCNO has
duplicate surveys. These 26 consumers have no matching cooktop survey rows
in the available pilot labels, so model-generated induction labels are
removed pending cooktop survey data. July 2 and 3, 2026 have complete
readings for all 26. Run them with:

```powershell
python batch_predict.py 2026-07-02 2026-07-03 --scnos "1111281754155480,1111281754313287,11132600VS006288,1122051212004877,1122051212272201,1122051218272307,1122051222135212,1122051326053643,1122051326059846,1122051326147288,1122051326272810,1122051326299096,112206A806395213,112206B706081767,112208B208295930,112208B608158428,112208B608180139,112208B608325058,112208B608326172,112413A023369976,112413A042258827,1163242151000850,1163272159003635,116583K022002068,116597M024003053,1211010300024338" --out "results/pilot41-jul2-3"
```

This makes up to 52 Bedrock requests (one per consumer-day); successful
existing results are skipped on rerun.

To run aggregate verdicts and daily mappings across the full dataset:

```powershell
python run_all.py --full
```

This continues to use the survey-derived appliance schedules and existing
EV, induction, AC, continuity, sanctioned-load, and duration guardrails.
Daily mappings are saved under `results/qwen3-coder-480b-a35b-ev-last-resort/`; the Qwen
model uses a separate RAG index so earlier model verdicts do not affect the
new run. To limit the date range, pass `--start-date` and `--end-date`.

## Running the deterministic pipeline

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

Use `python run_all.py --full` after `.env` is configured to also run
aggregate model verdicts and per-consumer, per-day equipment mappings. Run
each script individually to inspect outputs between steps.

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

Daily mapping remains a separate result from aggregate feature-card
verdicts. `python run_all.py --full` runs both paths against the same
cleaned readings and equipment survey, then stores daily mappings in the
model-specific results folder.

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

The production model route is direct Amazon Bedrock through Boto3. The
offline unit tests exercise the deterministic schedule and guardrail logic
without making Bedrock requests.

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
| `judge_config.py` | Bedrock model, region, budget, and RAG/reflection configuration |
| `bedrock_client.py` | Direct Boto3 Converse requests and JSON response validation |
| `bedrock_budget.py` | Local rolling 30-day Bedrock usage reservations and accounting |
| `judge.py` | Retrieval → draft → citation validation → reflection → hard gates → indexing |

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
