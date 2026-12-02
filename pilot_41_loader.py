"""Load the June-July pilot through its MSN -> UKSCNO -> SCNO crosswalk."""
import numpy as np
import pandas as pd

from config import (
    DOMESTIC_SERVICES_XLSX,
    EQUIPMENT_XLSX,
    EXCLUDED_CONSUMERS,
    PILOT_41_CONSUMPTION_CSV,
    PILOT_41_CROSSWALK_CSV,
)


_APPLIANCES = {
    "tube light": ("lighting", "Tube light"),
    "bulb": ("lighting", "Bulb"),
    "fan": ("fan", "Fan"),
    "television": ("other", "Television"),
    "fridge": ("fridge", "Fridge"),
    "mixer": ("other", "Mixer"),
    "ac": ("ac", "AC"),
    "motor": ("motor", "Motor"),
    "washing machine": ("other", "Washing machine"),
    "grinder": ("other", "Grinder"),
}
_COOKTOP_TYPES = {"induction_stove", "microwave_oven", "cooktop_other"}


def _identifier(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text or None


def _column(columns, parent, child):
    for candidate in columns:
        parts = str(candidate).split("|", maxsplit=1)
        if (len(parts) == 2 and parts[0].strip().lower() == parent
                and parts[1].strip().lower() == child):
            return candidate
    return None


def _load_domestic_services():
    domestic = pd.read_excel(
        DOMESTIC_SERVICES_XLSX,
        sheet_name="Services 600-2000 with Load",
        header=[0, 1],
    )
    domestic.columns = [
        f"{str(parent).strip()}|{str(child).strip()}" for parent, child in domestic.columns
    ]
    scno_col = next(c for c in domestic.columns if c.split("|", maxsplit=1)[0].strip().lower() == "scno")
    ukscno_col = next(c for c in domestic.columns if c.split("|", maxsplit=1)[0].strip().lower() == "ukscno")
    domestic = domestic.copy()
    domestic["__scno"] = domestic[scno_col].map(_identifier)
    domestic["__ukscno"] = domestic[ukscno_col].map(_identifier)
    domestic = domestic.dropna(subset=["__scno", "__ukscno"])

    duplicates = domestic[domestic["__ukscno"].duplicated(keep=False)]
    if not duplicates.empty:
        print(
            f"Pilot 41: {duplicates['__ukscno'].nunique()} duplicate domestic-services "
            "UKSCNOs; using the first listed survey row as requested."
        )
    domestic = domestic.drop_duplicates("__ukscno", keep="first")

    consumers = []
    equipment = []
    contract_col = _column(domestic.columns, "contracted load", "unnamed: 9_level_1")
    phase_col = _column(domestic.columns, "phase", "unnamed: 7_level_1")
    name_col = next(
        (c for c in domestic.columns if c.split("|", maxsplit=1)[0].strip().lower() == "name"),
        None,
    )
    for _, row in domestic.iterrows():
        scno = row["__scno"]
        if scno in EXCLUDED_CONSUMERS:
            continue
        contracted = pd.to_numeric(row.get(contract_col), errors="coerce") if contract_col else np.nan
        phase = pd.to_numeric(row.get(phase_col), errors="coerce") if phase_col else np.nan
        consumers.append({
            "scno_meter": scno,
            "ukscno": row["__ukscno"],
            "scno_survey": scno,
            "name": str(row.get(name_col, scno)) if name_col else scno,
            "sanctioned_kw": float(contracted) if pd.notna(contracted) else np.nan,
            "phase": int(phase) if pd.notna(phase) else np.nan,
        })

        for appliance, (equipment_type, subtype) in _APPLIANCES.items():
            wattage_col = _column(domestic.columns, appliance, "wattage")
            quantity_col = _column(domestic.columns, appliance, "no of appliances")
            total_col = _column(domestic.columns, appliance, "total load")
            if wattage_col is None and total_col is None:
                continue
            wattage = pd.to_numeric(row.get(wattage_col), errors="coerce") if wattage_col else np.nan
            quantity = pd.to_numeric(row.get(quantity_col), errors="coerce") if quantity_col else np.nan
            total_watts = pd.to_numeric(row.get(total_col), errors="coerce") if total_col else np.nan
            if pd.isna(quantity):
                quantity = 1
            if pd.isna(total_watts) and pd.notna(wattage):
                total_watts = wattage * quantity
            if pd.isna(total_watts) or total_watts <= 0:
                continue
            equipment.append({
                "scno": scno,
                "ukscno": row["__ukscno"],
                "type": equipment_type,
                "subtype": subtype,
                "qty": int(quantity),
                "raw_wattage_w": float(wattage) if pd.notna(wattage) else np.nan,
                "running_kw": float(total_watts) / 1000.0,
                "cycling": "yes" if equipment_type in {"ac", "fridge"} else "no",
                "always_on": "yes" if equipment_type == "fridge" else "no",
                "sessions_per_day": np.nan,
                "window_1": "unknown",
                "window_2": np.nan,
                "window_3": np.nan,
                "kw_basis": "domestic services total load",
                "source": "Domestic Services with Load Particulars.xlsx",
                "verified_on": np.nan,
            })

    consumer_frame = pd.DataFrame(consumers)
    equipment_frame = pd.DataFrame(equipment)
    if not consumer_frame.empty:
        consumer_frame = consumer_frame.drop_duplicates("scno_meter", keep="first")

    return consumer_frame, equipment_frame, domestic


def _load_labeled_equipment():
    consumers = pd.read_excel(EQUIPMENT_XLSX, sheet_name="consumers")
    equipment = pd.read_excel(EQUIPMENT_XLSX, sheet_name="equipment")
    return consumers, equipment


def load_pilot_41_dataset():
    """Return readings, consumer metadata, and normalized surveyed equipment.

    Meters without an unambiguous UKSCNO crosswalk or matching SCNO survey
    are excluded rather than guessed. The caller can route using SCNO.
    """
    raw = pd.read_csv(PILOT_41_CONSUMPTION_CSV, dtype={"msn": str})
    raw["msn"] = raw["msn"].map(_identifier)
    raw["ts"] = pd.to_datetime(raw["ts"])

    crosswalk = pd.read_csv(
        PILOT_41_CROSSWALK_CSV,
        dtype={"UKSCNO": str, "MSN": str},
    )
    crosswalk["MSN"] = crosswalk["MSN"].map(_identifier)
    crosswalk["UKSCNO"] = crosswalk["UKSCNO"].map(_identifier)
    crosswalk = crosswalk.dropna(subset=["MSN", "UKSCNO"]).drop_duplicates(["MSN", "UKSCNO"])
    ambiguous_msn = crosswalk.groupby("MSN").UKSCNO.nunique()
    ambiguous_msn = set(ambiguous_msn[ambiguous_msn > 1].index)
    if ambiguous_msn:
        crosswalk = crosswalk[~crosswalk.MSN.isin(ambiguous_msn)]

    consumers, equipment, domestic = _load_domestic_services()
    crosswalk["__ukscno"] = crosswalk["UKSCNO"]
    scno_map = domestic[["__ukscno", "__scno"]].drop_duplicates("__ukscno")
    crosswalk = crosswalk.merge(scno_map, on="__ukscno", how="inner", validate="many_to_one")
    crosswalk = crosswalk.drop_duplicates("MSN", keep="first")
    meter_map = crosswalk[["MSN", "__ukscno", "__scno"]].rename(
        columns={"MSN": "msn", "__ukscno": "ukscno", "__scno": "scno"}
    )

    readings = raw.merge(meter_map, on="msn", how="inner", validate="many_to_one")
    readings = readings[~readings.scno.isin(EXCLUDED_CONSUMERS)]
    mapped_scnos = set(readings.scno.astype(str))
    consumers = consumers[consumers.scno_meter.astype(str).isin(mapped_scnos)].copy()
    equipment = equipment[equipment.scno.astype(str).isin(mapped_scnos)].copy()

    # The domestic-services workbook has ordinary appliances but no cooktop
    # fields. Preserve cooktop evidence only when the pilot labels cover this SCNO.
    _, labelled_equipment = _load_labeled_equipment()
    cooktops = labelled_equipment[
        labelled_equipment.type.astype(str).str.lower().isin(_COOKTOP_TYPES)
        & labelled_equipment.scno.astype(str).isin(mapped_scnos)
    ]
    if not cooktops.empty:
        equipment = pd.concat([equipment, cooktops], ignore_index=True)

    readings["name"] = readings.scno.map(
        consumers.set_index("scno_meter").name.to_dict()
    )
    readings["kw"] = pd.to_numeric(readings.wh_imp, errors="coerce") * 2 / 1000
    readings = readings.dropna(subset=["kw"])
    readings = readings.drop_duplicates(["scno", "ts"], keep="first")
    readings = readings[["ukscno", "scno", "name", "msn", "ts", "wh_imp", "kw"]]

    print(
        f"Pilot 41: mapped {readings.scno.nunique()} consumers from "
        f"{readings.msn.nunique()} meter serials; "
        f"{raw.msn.nunique() - readings.msn.nunique()} meter serials have no usable mapping."
    )
    return readings, consumers, equipment


def build_pilot41_profiles(readings):
    """Build per-consumer typical profiles and complete-day lists."""
    profiles = {}
    complete_days = {}
    frame = readings.copy()
    frame["date"] = frame.ts.dt.normalize()
    frame["slot"] = frame.ts.dt.hour * 2 + frame.ts.dt.minute // 30
    for scno, group in frame.groupby("scno"):
        counts = group.groupby("date").slot.nunique()
        days = counts.index[counts == 48]
        complete_days[scno] = days
        if len(days):
            grid = group[group.date.isin(days)].pivot(index="date", columns="slot", values="kw")
            profiles[scno] = grid.median(axis=0).reindex(range(48)).to_numpy(dtype=float)
        else:
            profiles[scno] = np.full(48, np.nan)
    return profiles, complete_days
