import os
"""Step 1-2: load readings, load equipment, build expected load, save clean Parquet.

Expected load per consumer is learned as a 48-slot (30-minute) median profile
from that consumer's own complete days. The median is robust to occasional
EV or appliance events while preserving the household's normal time-of-day
shape.
"""
import pandas as pd, numpy as np
from config import (CONSUMPTION_CSV, EQUIPMENT_XLSX, EXCLUDED_CONSUMERS, CONSUMER_EXCLUDED_DAYS,
    METER_SWAP, DATA_START, DATA_END, OUT_PATH)

def _apply_meter_swap(df):
    for scno, spec in METER_SWAP.items():
        day = pd.Timestamp(spec["date"])
        mytri = df.scno == scno
        swap_day = df.ts.dt.normalize() == day
        drop = mytri & swap_day & (
            ((df.msn == spec["old_msn"]) & (df.ts.dt.time > pd.Timestamp(spec["old_until"]).time())) |
            ((df.msn == spec["new_msn"]) & (df.ts.dt.time < pd.Timestamp(spec["new_from"]).time()))
        )
        df = df[~drop]
    return df

def _apply_excluded_days(df):
    for scno, days in CONSUMER_EXCLUDED_DAYS.items():
        for d in days:
            drop = (df.scno == scno) & (df.ts.dt.normalize() == pd.Timestamp(d))
            df = df[~drop]
    return df

def load_readings():
    df = pd.read_csv(CONSUMPTION_CSV, na_values=["\\N"], dtype={"SCNO": str})
    df.columns = ["ukscno", "scno", "name", "msn", "ts", "wh_imp"]
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.dropna(subset=["wh_imp"])
    df = df[~df.scno.isin(EXCLUDED_CONSUMERS)]
    df = _apply_meter_swap(df)
    df = _apply_excluded_days(df)
    df = df.drop_duplicates(["scno", "ts"], keep="first")
    df["kw"] = df.wh_imp * 2 / 1000
    return df

def common_complete_days(df):
    full_grid = pd.date_range(DATA_START, DATA_END, freq="30min")
    counts = {}
    for scno, g in df.groupby("scno"):
        present = g.set_index("ts").reindex(full_grid)
        counts[scno] = present.groupby(present.index.normalize()).wh_imp.apply(lambda s: s.notna().sum())
    M = pd.DataFrame(counts)
    return M.index[(M == 48).all(axis=1)]

def load_equipment():
    cons = pd.read_excel(EQUIPMENT_XLSX, sheet_name="consumers")
    equip = pd.read_excel(EQUIPMENT_XLSX, sheet_name="equipment")
    cons = cons[~cons.scno_meter.isin(EXCLUDED_CONSUMERS)]
    equip = equip[~equip.scno.isin(EXCLUDED_CONSUMERS)]
    return cons, equip

def fit_hourly_baseline(actual):
    """Return the consumer's typical load for each half-hour slot."""
    slots = actual.index.hour * 2 + actual.index.minute // 30
    return actual.groupby(slots).median().reindex(range(48))

def build_residuals(save_parquet=True):
    df = load_readings()
    good_days = common_complete_days(df)
    cons, _ = load_equipment()

    full_grid = pd.date_range(DATA_START, DATA_END, freq="30min")
    keep_mask = pd.Series(full_grid).dt.normalize().isin(good_days).values

    out = {}
    scales = {}
    for scno, g in df.groupby("scno"):
        actual = g.set_index("ts").kw.reindex(full_grid)
        baseline = fit_hourly_baseline(actual[keep_mask])
        scales[scno] = baseline.values
        slots = full_grid.hour * 2 + full_grid.minute // 30
        expected = baseline.reindex(slots).to_numpy()
        residual = (actual - expected)[keep_mask]
        out[scno] = residual

    R = pd.DataFrame(out)
    R.index.name = "ts"
    scales = pd.DataFrame(scales, index=[f"slot_{slot:02d}" for slot in range(48)]).T
    if save_parquet:
        R.to_parquet(os.path.join(OUT_PATH, "residuals.parquet"))
        scales.to_parquet(os.path.join(OUT_PATH, "scales.parquet"))
    return R, good_days, cons, scales

def build_recent_profile(df, scno, good_days, target_date, window_days=14):
    window_start = target_date - pd.Timedelta(days=window_days)
    recent_days = [d for d in good_days if window_start <= d < target_date]
    g = df[(df.scno == scno) & (df.ts.dt.normalize().isin(recent_days))].copy()
    g["slot"] = g.ts.dt.hour * 2 + g.ts.dt.minute // 30
    grp = g.groupby("slot").kw
    band = pd.DataFrame({
        "low": grp.quantile(0.1), "median": grp.median(),
        "high": grp.quantile(0.9), "n_days": grp.count(),
    }).reindex(range(48))
    return band, len(recent_days)

if __name__ == "__main__":
    R, good_days, cons, scales = build_residuals()
    print(f"consumers: {R.shape[1]}, timestamps kept: {R.shape[0]} "
          f"({R.shape[0]//48} complete days, common to all consumers)")
    print(f"date range of kept days: {good_days.min().date()} to {good_days.max().date()}")
    print("\nfitted hour-wise median baseline per consumer (kW):")
    print(scales.round(2).to_string())
    print("\nresidual summary per consumer (kW) after calibration:")
    print(R.describe().T[["mean","std","min","max"]].round(2))