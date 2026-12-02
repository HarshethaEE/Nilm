"""Direct Amazon Bedrock Converse client with validated JSON responses."""
import json
import os
import time
from functools import lru_cache

import boto3
import jsonschema
from botocore.config import Config

from bedrock_budget import reserve_budget, settle_budget, token_cost
from judge_config import (
    AWS_REGION,
    MODEL_ID,
    MAX_TOKENS,
    RETRIES,
    TEMPERATURE,
    TIMEOUT_S,
)


@lru_cache(maxsize=1)
def _client():
    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        raise RuntimeError(
            "Set AWS_BEARER_TOKEN_BEDROCK in the project .env to a newly rotated "
            "Amazon Bedrock API key."
        )
    return boto3.client(
        "bedrock-runtime",
        region_name=AWS_REGION,
        config=Config(
            connect_timeout=10,
            read_timeout=TIMEOUT_S,
            retries={"max_attempts": 1},
        ),
    )


def converse_json(system, user, schema, schema_name, max_tokens=None, temperature=None):
    max_tokens = MAX_TOKENS if max_tokens is None else max_tokens
    temperature = TEMPERATURE if temperature is None else temperature
    client = _client()
    contract = (
        "\n\nReturn only the JSON object itself: do not wrap it in another object "
        "or add markdown or surrounding text. Match this JSON Schema exactly:\n"
        f"{json.dumps(schema, separators=(',', ':'))}"
    )
    system_text = system + contract
    request_id, reservation = reserve_budget(
        system_text + user,
        max_tokens=max_tokens,
        retries=RETRIES,
    )
    actual_cost = 0.0
    unknown_attempt_cost = False
    last_error = None

    for attempt in range(RETRIES):
        response_received = False
        try:
            response = client.converse(
                modelId=MODEL_ID,
                system=[{"text": system_text}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={
                    "maxTokens": max_tokens,
                    "temperature": temperature,
                },
            )
            response_received = True
            actual_cost += token_cost(response.get("usage", {}))
            if response.get("stopReason") == "max_tokens":
                raise RuntimeError(
                    f"{schema_name} response was truncated at {max_tokens} tokens."
                )
            text = "".join(
                block["text"]
                for block in response["output"]["message"]["content"]
                if "text" in block
            )
            raw = json.loads(text)
            if (
                isinstance(raw, dict)
                and set(raw) == {schema_name}
                and isinstance(raw[schema_name], dict)
            ):
                raw = raw[schema_name]
            jsonschema.validate(raw, schema)
            settle_budget(request_id, actual_cost)
            return raw
        except Exception as exc:
            last_error = exc
            if not response_received or not isinstance(response, dict) or "usage" not in response:
                unknown_attempt_cost = True
            if attempt + 1 < RETRIES:
                time.sleep(2 ** attempt)

    settle_budget(
        request_id,
        reservation if unknown_attempt_cost else actual_cost,
    )
    raise RuntimeError(
        f"{schema_name} Bedrock call failed after {RETRIES} attempts: {last_error}"
    ) from last_error
