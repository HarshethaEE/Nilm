"""Run deterministic analysis, with an opt-in Bedrock-backed full run."""
import argparse
import subprocess
import sys

from config import DATA_END, DATA_START

STEPS = ["loader.py", "heatmaps.py", "episodes.py", "feature_cards.py"]


def run_step(step, *args):
    print(f"\n{'='*60}\nRunning {step}\n{'='*60}")
    result = subprocess.run([sys.executable, step, *args])
    if result.returncode != 0:
        print(f"\n{step} failed - stopping.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run verdict judging and daily equipment mapping across the full dataset",
    )
    parser.add_argument("--start-date", default=DATA_START[:10])
    parser.add_argument("--end-date", default=DATA_END[:10])
    args = parser.parse_args()

    if args.full:
        from judge_config import LLM_PROVIDER

        if LLM_PROVIDER != "bedrock":
            raise SystemExit("Full runs require LLM_PROVIDER=bedrock in .env.")

    for step in STEPS:
        run_step(step)

    if args.full:
        run_step("judge.py")
        daily_out = "results/qwen3-coder-480b-a35b-ev-last-resort"
        run_step("batch_predict.py", args.start_date, args.end_date, "--out", daily_out)
        print(
            "\nFull run complete. Verdicts are in out/verdicts.json; "
            f"daily mappings are in {daily_out}/."
        )
    else:
        print("\nDone. Feature cards are in out/feature_cards.json.")
        print("Run `python judge.py` for verdicts, or `python run_all.py --full` for the full model pipeline.")


if __name__ == "__main__":
    main()
