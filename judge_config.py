"""Model-serving config. Only this file changes to point at a real endpoint -
everything in judge.py is written against the OpenAI-compatible API that a
local mock, a real vLLM-backed HF Inference Endpoint, and the HF Inference
Providers router all expose identically.
"""
import os
from dotenv import load_dotenv
load_dotenv()

# Works against either:
#  - the HF Inference Providers router (recommended - pay per request, no
#    idle billing, nothing to deploy):
#      HF_ENDPOINT_URL=https://router.huggingface.co/v1
#      HF_MODEL_ID=Qwen/Qwen3.5-4B:featherless-ai   (or another provider suffix)
#  - a dedicated HF Inference Endpoint you deployed yourself (see run_batch.py) -
#    copy the URL from the HF console AND append /v1 yourself, e.g.
#      HF_ENDPOINT_URL=https://xxxx.us-east-1.aws.endpoints.huggingface.cloud/v1
#  - the local mock server (default here, for testing without any live model)
# IMPORTANT: HF_ENDPOINT_URL must include the trailing /v1 itself - the
# client uses it exactly as given, it does not append /v1 for you.
HF_ENDPOINT_URL = os.environ.get("HF_ENDPOINT_URL", "http://127.0.0.1:8811/v1")
HF_TOKEN = os.environ.get("HF_TOKEN", "mock-token")
MODEL_ID = os.environ.get("HF_MODEL_ID", "Qwen/Qwen3.5-4B")
PROMPT_VERSION = "v2-rag-reflect-2026-09-22"

# Qwen3.5 exposes a thinking/non-thinking switch. This task (read a small
# structured card, apply stated rules, emit JSON) doesn't need long
# reasoning chains, so non-thinking mode is the right default - verify the
# exact serving flag name against the model's card when you deploy, vLLM
# serving flags for Qwen3.5 have moved between releases.
ENABLE_THINKING = False
TEMPERATURE = 0.2  # Qwen's own guidance warns against temperature=0 in
                    # thinking mode; kept low but nonzero here regardless
MAX_TOKENS = 500
TIMEOUT_S = 60
RETRIES = 3
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "verdict_cache.json")

# RAG
RAG_TOP_K = 3

# Self-reflection: after the draft verdict, run one critique pass that
# checks it against the same card + search results before accepting it.
SELF_REFLECT = True
