"""Full batch run against a real, DEDICATED Hugging Face Inference Endpoint,
with the endpoint started and paused automatically - so a monthly run
doesn't leave a billed GPU running by accident.

Only needed if you deployed your own dedicated endpoint. If you're using
the HF Inference Providers router instead (the recommended path - pay per
request, nothing to deploy or pause), skip this script entirely and just
run `python3 judge.py` directly once HF_ENDPOINT_URL/HF_TOKEN/HF_MODEL_ID
are set to the router in .env.

Needs, in .env (see .env.example):
  HF_ENDPOINT_NAME   - the endpoint's name, as shown in the HF console
                        (NOT the URL - this script looks up the URL itself)
  HF_NAMESPACE       - your username or org the endpoint belongs to
  HF_TOKEN

Usage:
  python3 run_batch.py
"""
import os, sys, subprocess
from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import get_inference_endpoint

ENDPOINT_NAME = os.environ.get("HF_ENDPOINT_NAME")
NAMESPACE = os.environ.get("HF_NAMESPACE")
HF_TOKEN = os.environ.get("HF_TOKEN")

def main():
    if not ENDPOINT_NAME or not NAMESPACE:
        print("Set HF_ENDPOINT_NAME and HF_NAMESPACE in .env first "
              "(the endpoint's name and your username/org, from the HF console URL).")
        sys.exit(1)

    endpoint = get_inference_endpoint(ENDPOINT_NAME, namespace=NAMESPACE, token=HF_TOKEN)
    print(f"Endpoint status: {endpoint.status}")

    if endpoint.status in ("paused", "scaledToZero"):
        print("Resuming endpoint...")
        endpoint.resume()

    print("Waiting for endpoint to be ready (this can take a minute or two on cold start)...")
    endpoint.wait(timeout=600)
    print(f"Ready. URL: {endpoint.url}")

    # judge.py reads HF_ENDPOINT_URL from the environment (via judge_config.py)
    # and uses it exactly as given (no /v1 auto-appended) - the HF API
    # returns the bare endpoint URL without /v1, so add it here
    os.environ["HF_ENDPOINT_URL"] = endpoint.url.rstrip("/") + "/v1"

    print("\nRunning feature_cards.py + judge.py ...")
    for step in ["feature_cards.py", "judge.py"]:
        result = subprocess.run([sys.executable, step], env=os.environ)
        if result.returncode != 0:
            print(f"{step} failed - pausing endpoint before exiting.")
            endpoint.pause()
            sys.exit(1)

    print("\nPausing endpoint...")
    endpoint.pause()
    print("Done. Verdicts are in out/verdicts.json. Endpoint is paused (not billing).")

if __name__ == "__main__":
    main()
