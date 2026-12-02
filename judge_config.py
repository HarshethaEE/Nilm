"""Shared Amazon Bedrock and budget configuration."""
import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "bedrock").strip().lower()
if LLM_PROVIDER != "bedrock":
    raise ValueError("This configuration uses direct Amazon Bedrock calls; set LLM_PROVIDER=bedrock.")

MODEL_ID = os.environ.get(
    "LLM_MODEL_ID", "qwen.qwen3-coder-480b-a35b-v1:0"
).strip()
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1").strip()
PROMPT_VERSION = "v5-qwen3-coder-bedrock-direct-ev-last-resort-2026-10-28"

TEMPERATURE = 0.2
MAX_TOKENS = 500
TIMEOUT_S = 300
RETRIES = 3
BUDGET_USD = float(os.environ.get("BEDROCK_BUDGET_USD", "5.0"))
BUDGET_DURATION_DAYS = int(os.environ.get("BEDROCK_BUDGET_DURATION_DAYS", "30"))
INPUT_COST_PER_MILLION = float(
    os.environ.get("BEDROCK_INPUT_COST_PER_MILLION", "0.53")
)
OUTPUT_COST_PER_MILLION = float(
    os.environ.get("BEDROCK_OUTPUT_COST_PER_MILLION", "2.12")
)
CACHE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "out", "verdict_cache.json"
)

RAG_TOP_K = 3
SELF_REFLECT = True
