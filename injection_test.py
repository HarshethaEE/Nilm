"""Step: injection test.

We have no real EV/induction labels, so we can't measure true accuracy
directly. What we CAN do: plant synthetic events of known shape, duration
and kW into each consumer's own real residual (their own real noise, their
own real background quirks - fridge cycling, appliance spikes, whatever is
actually in their data), then check whether detect_continuous() finds them.

Two separate questions this answers, per consumer:
  1. Recall: of the events we planted, what fraction did the detector find?
     (varies by shape and kW - tells us the smallest realistic load we can
     actually see in THIS consumer's data)
  2. False-alarm rate: running the SAME detector on the untouched residual
     (no injection) - this is exactly the candidate count from episodes.py.
     A consumer whose false-alarm rate is already high (406289) needs that
     explained before its recall numbers mean anything.

EV shapes now include more than one flat block, per the point that real EV
charging isn't always a clean constant draw:
  - flat: steady draw for the whole session
  - tapering: full draw, then ramps down over the last ~25% (charging
    slowing near full battery)
  - start_stop: draws, pauses, resumes (scheduled/smart charging)
"""
import numpy as np, pandas as pd
from loader import build_residuals
from episodes import (deviation_from_typical_day, deviation_series, noise_series,
                       detect_continuous, to_grid, load_fridge_kw, flag_possible_fridge)

rng = np.random.default_rng(7)

def make_ev_profile(shape, kw, duration_slots):
    if shape == "flat":
        return np.full(duration_slots, kw)
    if shape == "tapering":
        p = np.full(duration_slots, kw)
        tail = max(1, duration_slots // 4)
        p[-tail:] *= np.linspace(1, 0.25, tail)
        return p
    if shape == "start_stop":
        p = np.full(duration_slots, kw)
        # 1-2 pause blocks of 1-3 slots each
        for _ in range(rng.integers(1, 3)):
            start = rng.integers(0, max(1, duration_slots - 3))
            pause_len = rng.integers(1, 4)
            p[start:start + pause_len] = 0
        return p
    raise ValueError(shape)

def inject_ev(dev, index, kw, duration_h, shape):
    """Inject one EV-like event at a random night start (20:00-01:00, the
    realistic charging window), on a random day. Returns (new_dev, window)."""
    duration_slots = int(duration_h * 2)
    days = pd.Series(index.normalize().unique())
    day = days.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
    start_hr = rng.uniform(20, 25) % 24  # wraps past midnight
    start_ts = day + pd.Timedelta(hours=start_hr)
    start_ts = index[index.get_indexer([start_ts], method="nearest")[0]]
    start_pos = index.get_loc(start_ts)
    end_pos = min(start_pos + duration_slots, len(index))
    profile = make_ev_profile(shape, kw, end_pos - start_pos)
    new_dev = dev.copy()
    new_dev[start_pos:end_pos] += profile
    return new_dev, (start_pos, end_pos)

def inject_induction(dev, index, kw, duration_min, meal_hr):
    duration_slots = max(1, round(duration_min / 30))
    days = pd.Series(index.normalize().unique())
    day = days.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
    start_ts = day + pd.Timedelta(hours=meal_hr + rng.uniform(-0.5, 0.5))
    start_ts = index[index.get_indexer([start_ts], method="nearest")[0]]
    start_pos = index.get_loc(start_ts)
    end_pos = min(start_pos + duration_slots, len(index))
    profile = np.full(end_pos - start_pos, kw) * (rng.random(end_pos - start_pos) > 0.3)  # ragged
    new_dev = dev.copy()
    new_dev[start_pos:end_pos] += profile
    return new_dev, (start_pos, end_pos)

def overlaps(a, b, c, d):
    return min(b, d) - max(a, c) > 0

def run_ev_trials(dev0, noise, index, kw_list, shapes, duration_h=6, n_trials=25):
    rows = []
    for kw in kw_list:
        for shape in shapes:
            hits = 0
            for _ in range(n_trials):
                dev1, win = inject_ev(dev0, index, kw, duration_h, shape)
                eps = detect_continuous(dev1, noise, index)
                found = any(e["kind"] == "EV-like" and
                            overlaps(index.get_loc(e["start_ts"]), index.get_loc(e["end_ts"]) + 1, *win)
                            for e in eps)
                hits += found
            rows.append(dict(kw=kw, shape=shape, recall=round(hits / n_trials, 2)))
    return pd.DataFrame(rows)

def run_induction_trials(dev0, noise, index, kw_list, n_trials=25):
    rows = []
    for kw in kw_list:
        hits = 0
        for _ in range(n_trials):
            meal_hr = rng.choice([7, 13, 19])
            duration = rng.uniform(10, 40)
            dev1, win = inject_induction(dev0, index, kw, duration, meal_hr)
            eps = detect_continuous(dev1, noise, index)
            found = any(e["kind"] == "induction-like" and
                        overlaps(index.get_loc(e["start_ts"]), index.get_loc(e["end_ts"]) + 1, *win)
                        for e in eps)
            hits += found
        rows.append(dict(kw=kw, recall=round(hits / n_trials, 2)))
    return pd.DataFrame(rows)

def false_alarm_rate(dev0, noise, index, n_days):
    eps = pd.DataFrame(detect_continuous(dev0, noise, index))
    if eps.empty:
        return 0, 0
    ev = (eps.kind == "EV-like").sum()
    ind = (eps.kind == "induction-like").sum()
    return round(ev / n_days * 100, 1), round(ind / n_days * 100, 1)  # per 100 days

if __name__ == "__main__":
    R, good_days, cons, scales = build_residuals()
    fridge_kw = load_fridge_kw()
    n_days = R.shape[0] // 48

    for scno in R.columns:
        grid = to_grid(R[scno])
        _, typical = deviation_from_typical_day(grid)
        dev0 = deviation_series(R[scno], typical)
        noise = noise_series(dev0, R.index)

        fa_ev, fa_ind = false_alarm_rate(dev0, noise, R.index, n_days)
        print(f"\n=== ...{scno[-6:]}  (false-alarm rate on real data: "
              f"{fa_ev} EV-like / 100d, {fa_ind} induction-like / 100d) ===")

        ev_res = run_ev_trials(dev0, noise, R.index, kw_list=[1.0, 3.3, 7.0],
                                shapes=["flat", "tapering", "start_stop"])
        print(ev_res.pivot(index="kw", columns="shape", values="recall").to_string())

        ind_res = run_induction_trials(dev0, noise, R.index, kw_list=[1.0, 1.6, 2.0])
        print("induction recall by kW:", dict(zip(ind_res.kw, ind_res.recall)))
