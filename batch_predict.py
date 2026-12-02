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
    python batch_predict.py 2026-07-02 2026-07-03 --scnos <Pilot-41-SCNOs>
    python batch_predict.py 2026-08-25 2026-08-31 --out results/

When explicit SCNOs resolve through the Pilot 41 MSN crosswalk, the June-July
dataset and domestic-services appliance survey are selected automatically.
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
from pilot_41_loader import build_pilot41_profiles, load_pilot_41_dataset


def _is_budget_exhausted(error):
    message = str(error).lower()
    return "budget" in message and any(
        term in message for term in ("exceed", "limit", "max")
    )


def _recent_ac_history(consumer_results, target_date, lookback_days=7):
    """Count prior successful days with AC active at each half-hour slot."""
    target = pd.Timestamp(target_date).normalize()
    history = [0] * 48
    for day_text, result in consumer_results.get("days", {}).items():
        if "error" in result:
            continue
        day_date = pd.Timestamp(day_text).normalize()
        age_days = (target - day_date).days
        if not 1 <= age_days <= lookback_days:
            continue
        for i, slot in enumerate(result.get("slots", [])[:48]):
            if slot.get("ac", {}).get("active"):
                history[i] += 1
    return history


def _run_pilot41_batch(start_date, end_date, scnos, out_dir, dataset):
    df, consumers, equip = dataset
    profiles, good_days_by_scno = build_pilot41_profiles(df)
    dates = pd.date_range(start_date, end_date, freq="D")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_calls = len(scnos) * len(dates)
    done = 0
    t_start = time.time()

    for scno in scnos:
        scno = str(scno)
        out_file = out_path / f"{scno}.json"
        if out_file.exists():
            with open(out_file, encoding="utf-8") as f:
                consumer_results = json.load(f)
            print(f"  {scno[-6:]}: found existing {out_file}, resuming")
        else:
            consumer_results = {"scno": scno, "days": {}}

        eq_rows = equip[equip.scno.astype(str) == scno]
        if eq_rows.empty:
            print(f"  {scno[-6:]}: no appliance rows found, skipping consumer")
            continue
        typical_kw = profiles[scno]
        consumer = consumers[consumers.scno_meter.astype(str) == scno]
        sanctioned_kw = (
            float(consumer.sanctioned_kw.iloc[0])
            if not consumer.empty and pd.notna(consumer.sanctioned_kw.iloc[0])
            else None
        )
        good_days = good_days_by_scno[scno]

        for date in dates:
            done += 1
            elapsed = time.time() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            eta_min = (total_calls - done) / rate / 60 if rate > 0 else float("nan")
            print(
                f"[{done}/{total_calls}, ~{eta_min:.0f} min left] "
                f"{scno[-6:]} {date.date()}",
                end=" ",
            )
            day = df[
                (df.scno.astype(str) == scno)
                & (df.ts.dt.normalize() == date)
            ].sort_values("ts")
            existing = consumer_results["days"].get(str(date.date()))
            if existing is not None and "error" not in existing:
                print("- already have a result, skipping (not re-spending credits)")
                continue
            if len(day) != 48:
                print(f"- skipped ({len(day)} readings, need 48)")
                consumer_results["days"][str(date.date())] = {
                    "error": f"only {len(day)} readings, need 48"
                }
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(consumer_results, f, indent=2, default=str)
                continue

            try:
                recent_profile = build_recent_profile(
                    df, scno, good_days, target_date=date)
                boundary_context = build_boundary_context(df, scno, date)
                mapping = disaggregate_day(
                    scno,
                    date,
                    day.kw.to_numpy(),
                    eq_rows,
                    typical_kw=typical_kw,
                    recent_profile=recent_profile,
                    sanctioned_kw=sanctioned_kw,
                    boundary_context=boundary_context,
                    ac_history=_recent_ac_history(consumer_results, date),
                )
                consumer_results["days"][str(date.date())] = mapping
                n_ind = sum(slot["induction"]["active"] for slot in mapping["slots"])
                n_ev = sum(slot["ev"]["active"] for slot in mapping["slots"])
                n_ac = sum(slot["ac"]["active"] for slot in mapping["slots"])
                n_flags = sum(len(slot.get("flags", [])) for slot in mapping["slots"])
                print(f"- induction:{n_ind} ev:{n_ev} ac:{n_ac} flags:{n_flags}")
            except Exception as e:
                print(f"- ERROR: {e}")
                consumer_results["days"][str(date.date())] = {"error": str(e)}
                if "402" in str(e) or "depleted" in str(e).lower() or _is_budget_exhausted(e):
                    with open(out_file, "w", encoding="utf-8") as f:
                        json.dump(consumer_results, f, indent=2, default=str)
                    print(
                        f"\nOut of inference credits - stopping. Completed results are "
                        f"saved in {out_path}/. Re-run the same command to resume."
                    )
                    sys.exit(1)

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(consumer_results, f, indent=2, default=str)
        print(f"  saved {out_file}")

    print(
        f"\nDone. {total_calls} consumer-days processed in "
        f"{(time.time() - t_start) / 60:.1f} min. Results in {out_path}/"
    )


def run_batch(start_date, end_date, scnos=None, out_dir="results"):
    if scnos:
        pilot41_dataset = load_pilot_41_dataset()
        pilot41_scnos = set(pilot41_dataset[0].scno.astype(str).unique())
        requested = [str(scno) for scno in scnos]
        selected_pilot41 = [scno for scno in requested if scno in pilot41_scnos]
        if selected_pilot41:
            if len(selected_pilot41) != len(requested):
                raise ValueError(
                    "The requested SCNOs span the original and Pilot 41 datasets. "
                    "Run each dataset in a separate batch command."
                )
            return _run_pilot41_batch(
                start_date, end_date, requested, out_dir, pilot41_dataset)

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
                with open(out_file, "w") as f:
                    json.dump(consumer_results, f, indent=2, default=str)
                continue

            try:
                recent_profile = build_recent_profile(df, scno, good_days, target_date=date)
                boundary_context = build_boundary_context(df, scno, date)
                mapping = disaggregate_day(
                    scno, date, day.kw.values, eq_rows, typical_kw=typical_kw,
                    recent_profile=recent_profile, sanctioned_kw=sanctioned_kw,
                    ev_history=fc.get("ev_candidate"), induction_history=fc.get("induction_candidate"),
                    detector_reliable=fc.get("detector_reliable"), boundary_context=boundary_context,
                    ac_history=_recent_ac_history(consumer_results, date))
                consumer_results["days"][str(date.date())] = mapping
                n_ind = sum(1 for s in mapping["slots"] if s["induction"]["active"])
                n_ev = sum(1 for s in mapping["slots"] if s["ev"]["active"])
                n_ac = sum(1 for s in mapping["slots"] if s["ac"]["active"])
                n_flags = sum(len(s.get("flags", [])) for s in mapping["slots"])
                print(f"- induction:{n_ind} ev:{n_ev} ac:{n_ac} flags:{n_flags}")
            except Exception as e:
                print(f"- ERROR: {e}")
                consumer_results["days"][str(date.date())] = {"error": str(e)}
                if ("402" in str(e) or "depleted" in str(e).lower()
                        or _is_budget_exhausted(e)):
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
    parser.add_argument(
        "--scnos",
        help="comma-separated SCNOs; Pilot 41 data is selected automatically when all IDs map there",
    )
    parser.add_argument("--out", default="results", help="output directory (default: results/)")
    args = parser.parse_args()

    scno_list = args.scnos.split(",") if args.scnos else None
    run_batch(args.start_date, args.end_date, scnos=scno_list, out_dir=args.out)
