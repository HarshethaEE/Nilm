"""Step 4: episode detection.

Two more things happen before we can look for EV/induction shapes:
1. Remove each consumer's own typical day-shape (the diurnal AC pattern
   seen in the heatmaps) by subtracting their per-time-of-day median
   across all days. What's left is "how unusual is this day at this hour,
   relative to this consumer's own normal" - which is what an episode
   actually needs to stand out against.
2. Estimate per-slot noise (robust std) from that deviation series, so
   "is this a real episode" is judged relative to each consumer's own
   noise floor, not a fixed kW threshold.

Then:
- EV-like: a long (>=4h), flat (low coefficient of variation) run where the
  deviation is consistently above the noise floor.
- Induction-like: a short (<=1h) burst inside a plausible meal window.
"""
import pandas as pd, numpy as np
from loader import build_residuals, EQUIPMENT_XLSX

MEAL_WINDOWS = [(6, 10), (11, 15), (17, 22)]
EV_MIN_SLOTS = 8      # 4 hours at 30-min resolution
EV_Z = 3.0             # rolling-mean z-score vs this consumer's own noise
EV_CV_MAX = 0.5        # flatness requirement
IND_MAX_SLOTS = 2       # <=1 hour
IND_Z = 3.0

def to_grid(series):
    df = series.rename("kw").reset_index()
    df["date"] = df["ts"].dt.normalize()
    df["slot"] = df["ts"].dt.hour * 2 + df["ts"].dt.minute // 30
    return df.pivot(index="date", columns="slot", values="kw")

def deviation_from_typical_day(grid):
    """grid: day x slot. Subtract the per-slot median across days."""
    typical = grid.median(axis=0)
    return grid.sub(typical, axis=1), typical

def robust_noise_per_slot(dev_grid):
    """Per-slot (per time-of-day) noise, not one flat number for the whole day.
    Variance is heteroscedastic across the day - e.g. midday cooking/motor use
    is naturally noisier than 3am - so a single global noise floor makes noisy
    hours look falsely significant (this showed up as a flood of false
    'induction-like' flags at midday for one consumer, traced to exactly this).
    """
    med = dev_grid.median(axis=0)
    mad = (dev_grid - med).abs().median(axis=0)
    return (1.4826 * mad).clip(lower=0.05)

def runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return out

def in_any_window(hour):
    return any(a <= hour < b for a, b in MEAL_WINDOWS)

def load_fridge_kw():
    """Per-consumer fridge rated kW, from the equipment sheet - used to flag
    candidate episodes that could plausibly just be a fridge compressor
    cycle rather than a real EV/induction event."""
    equip = pd.read_excel(EQUIPMENT_XLSX, sheet_name="equipment")
    fr = equip[equip.type == "fridge"].groupby("scno").running_kw.sum()
    return fr.to_dict()

def flag_possible_fridge(eps_df, fridge_kw, tol=0.25, max_duration_h=3.0):
    """Fridges here cycle roughly 4x/day - each 'on' compressor run lasts
    somewhere around 1-3h depending on duty cycle, not a full day, and not a
    quick <=1h burst either. A candidate episode whose duration falls in
    that range AND whose average kW is close to this consumer's known
    fridge rating is flagged as 'possible_fridge' rather than silently
    counted as an EV/induction candidate - the pipeline shouldn't guess
    which one it is, just surface the ambiguity for review."""
    if eps_df.empty or fridge_kw is None:
        eps_df["possible_fridge"] = False
        return eps_df
    close_kw = (eps_df.mean_kw - fridge_kw).abs() <= max(tol * fridge_kw, 0.1)
    plausible_duration = eps_df.duration_h.between(0.5, max_duration_h)
    eps_df["possible_fridge"] = close_kw & plausible_duration
    return eps_df

def deviation_series(R_col, typical):
    """Continuous (not day-chopped) deviation-from-typical-day series, so a
    run crossing midnight stays one run. typical is indexed by slot (0-47);
    map each timestamp to its slot to look up the right typical value."""
    slot = R_col.index.hour * 2 + R_col.index.minute // 30
    return R_col.values - typical.reindex(slot).values

def noise_series(dev, index):
    """Per-slot noise, looked up per timestamp, on the continuous series."""
    slot = index.hour * 2 + index.minute // 30
    df = pd.DataFrame({"dev": dev, "slot": slot})
    per_slot = df.groupby("slot").dev.apply(
        lambda x: max(1.4826 * (x - x.median()).abs().median(), 0.05))
    return per_slot.reindex(slot).values

def detect_continuous(dev, noise, index, min_z=2.0):
    """Scan the WHOLE timeline at once (not day-by-day), so an episode that
    crosses midnight is found as one run instead of being cut in two at the
    day boundary and double-counted.

    Every run that clears min_z gets kept - not just ones that happen to
    match the EV or induction shape. A run that's significant but doesn't
    fit either shape is kept as 'miscellaneous' rather than silently
    dropped or forced into one of the two target labels: it could easily be
    a water pump, geyser, iron, or any other appliance not on the survey.

    min_z is NOT a fixed global constant - see calibrate_min_z(). A single
    number for every consumer either buries real events (too high) or
    floods 'miscellaneous' with ordinary noise (too low, as the first
    attempt at min_z=2.0 did - 56-87% of days flagged for every consumer,
    including ones with zero candidates before). It has to be fit per
    consumer against their own noise characteristics.
    """
    z = dev / np.maximum(noise, 0.05)
    episodes = []
    for a, b in runs(z > 1.0):
        length = b - a
        seg = dev[a:b]
        seg_z = z[a:b]
        start_ts = index[a]
        start_hr = start_ts.hour + start_ts.minute / 60
        if seg_z.mean() <= min_z:
            continue
        is_ev = (length >= EV_MIN_SLOTS and seg_z.mean() > EV_Z and
                 (seg.std() / max(abs(seg.mean()), 0.05)) < EV_CV_MAX)
        is_ind = (length <= IND_MAX_SLOTS and seg_z.mean() > IND_Z and in_any_window(start_hr))
        kind = "EV-like" if is_ev else ("induction-like" if is_ind else "miscellaneous")
        episodes.append(dict(date=start_ts.normalize(), kind=kind,
                              start_ts=start_ts, end_ts=index[b - 1],
                              start_hr=round(start_hr, 1), duration_h=length / 2,
                              mean_kw=seg.mean(),
                              flatness_cv=seg.std() / max(abs(seg.mean()), 0.05) if length > 1 else np.nan))
    return episodes

TARGET_EVENTS_PER_100D = 20   # calibration target: at most ~1 flagged event every 5 days

def calibrate_min_z(dev, noise, index, target=TARGET_EVENTS_PER_100D):
    """Pick the smallest min_z (most sensitive) for THIS consumer such that
    the total flagged-event rate on their own real data doesn't exceed the
    target. Same idea as calibrating a detection threshold against a
    false-alarm budget - just applied to the significance bar instead of a
    downstream classifier."""
    n_days = len(index) / 48
    for z in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]:
        n_events = len(detect_continuous(dev, noise, index, min_z=z))
        if n_events / n_days * 100 <= target:
            return z
    return 6.0  # fell through: even the strictest bar doesn't hit target - flag this consumer

def detect_all(R):
    all_eps = {}
    typicals = {}
    noises = {}
    min_zs = {}
    fridge_kw = load_fridge_kw()
    for scno in R.columns:
        grid = to_grid(R[scno])
        _, typical = deviation_from_typical_day(grid)   # still need the per-slot typical shape
        dev = deviation_series(R[scno], typical)
        noise = noise_series(dev, R.index)
        min_z = calibrate_min_z(dev, noise, R.index)
        min_zs[scno] = min_z
        eps = pd.DataFrame(detect_continuous(dev, noise, R.index, min_z=min_z))
        eps = flag_possible_fridge(eps, fridge_kw.get(scno))
        all_eps[scno] = eps
        typicals[scno] = typical
        noises[scno] = pd.Series(noise, index=R.index).groupby(
            R.index.hour * 2 + R.index.minute // 30).first()
    return all_eps, typicals, noises, min_zs

def summarize(eps_df, n_days):
    """Turn a consumer's raw episode list into a schedule summary.
    Episodes flagged possible_fridge are excluded from every count - not
    evidence either way until someone can rule the fridge in or out.
    'miscellaneous' is reported on its own: real, significant, recurring
    load that doesn't match either target shape - likely an appliance not
    on the survey, not a false alarm to discard.

    Reports BOTH the median (typical case) and the strongest single episode
    (max kw, and separately the flattest/cleanest one). A median alone can
    hide the most important evidence: a household with many weak, noisy
    candidates mixed with one very clean, very large, sustained block will
    show a misleadingly small median. The strongest episode is what a
    reviewer - human or model - actually needs to see."""
    if eps_df is None or eps_df.empty:
        return {}, 0
    real = eps_df[~eps_df.possible_fridge]
    n_fridge = int(eps_df.possible_fridge.sum())
    out = {}
    for kind, g in real.groupby("kind"):
        days = g.date.nunique()
        strongest = g.loc[g.mean_kw.idxmax()]
        cleanest = g.loc[g.flatness_cv.idxmin()] if g.flatness_cv.notna().any() else strongest
        out[kind] = dict(
            days_seen=days, days_total=n_days, frac_days=round(days / n_days, 2),
            median_start_hr=round(g.start_hr.median(), 1),
            median_duration_h=round(g.duration_h.median(), 1),
            median_kw=round(g.mean_kw.median(), 2),
            strongest_kw=round(float(strongest.mean_kw), 2),
            strongest_duration_h=round(float(strongest.duration_h), 1),
            strongest_date=str(strongest.date.date()),
            cleanest_flatness_cv=round(float(cleanest.flatness_cv), 2) if pd.notna(cleanest.flatness_cv) else None,
        )
    return out, n_fridge

if __name__ == "__main__":
    R, good_days, cons, scales = build_residuals()
    all_eps, typicals, noises, min_zs = detect_all(R)
    n_days = R.shape[0] // 48
    for scno in R.columns:
        eps = all_eps[scno]
        flag = "  ** even min_z=6.0 (strictest) still exceeds target - unreliable consumer **" if min_zs[scno] >= 6.0 else ""
        print(f"\n=== ...{scno[-6:]}  (calibrated min_z={min_zs[scno]}, "
              f"{len(eps)} significant episodes){flag} ===")
        if eps.empty:
            print("  none found")
            continue
        summ, n_fridge = summarize(eps, n_days)
        if n_fridge:
            print(f"  ({n_fridge} candidates excluded as possible fridge-compressor cycles)")
        if not summ:
            print("  none remaining after fridge check")
            continue
        for kind in ["EV-like", "induction-like", "miscellaneous"]:
            if kind not in summ:
                continue
            s = summ[kind]
            label = "unexplained (not EV/induction shaped - check other appliances)" if kind == "miscellaneous" else kind
            print(f"  {label}: {s['days_seen']}/{s['days_total']} days ({s['frac_days']:.0%}), "
                  f"~{s['median_start_hr']}h start, {s['median_duration_h']}h duration, {s['median_kw']} kW")
