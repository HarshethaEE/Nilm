"""
Batch runner for the induction/EV detection pipeline.

Runs disaggregate_day() for every consumer across a date range and saves
results to JSON files - one per consumer, containing every day's full
slot-level result (labels, flags, day warnings). The dashboard reads
these files; it never calls the model live.

This is a genuinely slow, real-inference job (each day = one LLM call,
several seconds), so it's meant to be run once ahead of time, not on
every dashboard load. Errors on individual consumer/day combinations are
caught and recorded rather than stopping the whole batch - a bad day for
one consumer shouldn't lose results for the other 9.

Usage:
    python batch_predict.py 2026-08-25 2026-08-31
    python batch_predict.py 2026-08-25 2026-08-31 --scnos 1122051212406289,1122051326074341
    python batch_predict.py 2026-08-25 2026-08-31 --out results/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from loader import build_residuals, load_readings, load_equipment, build_recent_profile
from episodes import load_fridge_kw
from feature_cards import build_card
from disaggregate import disaggregate_day, build_typical_profile, build_boundary_context


def run_batch(start_date, end_date, scnos=None, out_dir="results"):
    print("Loading residuals, equipment, and readings (this covers all consumers, done once)...")
    R, good_days, cons, scales = build_residuals()
    _, equip = load_equipment()
    df = load_readings()

    fridge_kw = load_fridge_kw()
    n_days = R.shape[0] // 48

    target_scnos = scnos or list(R.columns)
    dates = pd.date_range(start_date, end_date, freq="D")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    total_calls = len(target_scnos) * len(dates)
    done = 0
    t_start = time.time()

    for scno in target_scnos:
        out_file = out_path / f"{scno}.json"
        if out_file.exists():
            with open(out_file) as f:
                consumer_results = json.load(f)
            print(f"  {scno[-6:]}: found existing {out_file}, resuming - already-succeeded days will be skipped")
        else:
            consumer_results = {"scno": scno, "days": {}}
        eq_rows = equip[equip.scno == scno]
        if eq_rows.empty:
            print(f"  {scno[-6:]}: no equipment rows found, skipping consumer entirely")
            continue

        typical_kw = build_typical_profile(scales, scno)
        sanctioned_kw = (float(cons[cons.scno_meter == scno].sanctioned_kw.iloc[0])
                         if (cons.scno_meter == scno).any() else None)
        fc = build_card(scno, R, cons, equip, fridge_kw, n_days)

        out_file = out_path / f"{scno}.json"
        for date in dates:
            done += 1
            elapsed = time.time() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            eta_min = (total_calls - done) / rate / 60 if rate > 0 else float("nan")
            print(f"[{done}/{total_calls}, ~{eta_min:.0f} min left] {scno[-6:]} {date.date()}", end=" ")

            day = df[(df.scno == scno) & (df.ts.dt.normalize() == date)].sort_values("ts")
            existing = consumer_results["days"].get(str(date.date()))
            if existing is not None and "error" not in existing:
                print("- already have a result, skipping (not re-spending credits)")
                continue
            if len(day) != 48:
                print(f"- skipped ({len(day)} readings, need 48)")
                consumer_results["days"][str(date.date())] = {"error": f"only {len(day)} readings, need 48"}
                continue

            try:
                recent_profile = build_recent_profile(df, scno, good_days, target_date=date)
                boundary_context = build_boundary_context(df, scno, date)
                mapping = disaggregate_day(
                    scno, date, day.kw.values, eq_rows, typical_kw=typical_kw,
                    recent_profile=recent_profile, sanctioned_kw=sanctioned_kw,
                    ev_history=fc.get("ev_candidate"), induction_history=fc.get("induction_candidate"),
                    detector_reliable=fc.get("detector_reliable"), boundary_context=boundary_context)
                consumer_results["days"][str(date.date())] = mapping
                n_ind = sum(1 for s in mapping["slots"] if s["induction"]["active"])
                n_ev = sum(1 for s in mapping["slots"] if s["ev"]["active"])
                n_flags = sum(len(s.get("flags", [])) for s in mapping["slots"])
                print(f"- induction:{n_ind} ev:{n_ev} flags:{n_flags}")
            except Exception as e:
                print(f"- ERROR: {e}")
                consumer_results["days"][str(date.date())] = {"error": str(e)}
                if "402" in str(e) or "depleted" in str(e).lower():
                    with open(out_file, "w") as f:
                        json.dump(consumer_results, f, indent=2, default=str)
                    print(f"\nOut of inference credits - stopping the batch here rather than retrying "
                          f"through the remaining {total_calls - done} calls, all of which would fail "
                          f"the same way. Everything that succeeded so far is saved in {out_path}/. "
                          f"Once credits are back, re-run this exact same command - it will resume "
                          f"from here and skip every day that already succeeded.")
                    sys.exit(1)

            # Save after EVERY day, success or failure - real credits are
            # spent per call, so a crash or running out of credits mid-week
            # must never lose days that already succeeded and were paid for.
            with open(out_file, "w") as f:
                json.dump(consumer_results, f, indent=2, default=str)

        print(f"  saved {out_file}")

    print(f"\nDone. {total_calls} consumer-days processed in {(time.time()-t_start)/60:.1f} min. "
          f"Results in {out_path}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start_date", help="e.g. 2026-08-25")
    parser.add_argument("end_date", help="e.g. 2026-08-31")
    parser.add_argument("--scnos", help="comma-separated SCNOs; default is all consumers in the dataset")
    parser.add_argument("--out", default="results", help="output directory (default: results/)")
    args = parser.parse_args()

    scno_list = args.scnos.split(",") if args.scnos else None
    run_batch(args.start_date, args.end_date, scnos=scno_list, out_dir=args.out)