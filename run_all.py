"""Runs the full pipeline in order: load -> residual -> heatmaps -> episode
detection -> feature cards. Stops before judge.py, since that step needs a
live model endpoint (see README) - run it separately once HF_ENDPOINT_URL
is set.
"""
import subprocess, sys

STEPS = ["loader.py", "heatmaps.py", "episodes.py", "feature_cards.py"]

for step in STEPS:
    print(f"\n{'='*60}\nRunning {step}\n{'='*60}")
    result = subprocess.run([sys.executable, step])
    if result.returncode != 0:
        print(f"\n{step} failed - stopping.")
        sys.exit(1)

print("\nDone. Feature cards are in out/feature_cards.json.")
print("Next: set HF_ENDPOINT_URL / HF_TOKEN (see .env.example) and run judge.py,")
print("or run mock_vllm_server.py in one terminal and judge.py in another to test locally.")
