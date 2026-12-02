from bedrock_client import converse_json


SMOKE_SCHEMA = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}

result = converse_json(
    "Return a short confirmation in the required JSON format.",
    "Confirm that a direct Boto3 call to Amazon Bedrock succeeded.",
    SMOKE_SCHEMA,
    "bedrock_smoke_test",
    max_tokens=100,
)
print(result["message"])