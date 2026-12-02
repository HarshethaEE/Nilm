"""Pipeline configuration - EV / induction detection, pilot phase."""

import os
_HERE = os.path.dirname(os.path.abspath(__file__))

CONSUMPTION_CSV = os.path.join(_HERE, "data", "consumption_4_months.csv")
EQUIPMENT_XLSX = os.path.join(_HERE, "data", "pilot_equipment_labels.xlsx")
PILOT_41_CONSUMPTION_CSV = os.path.join(_HERE, "data", "pilot_41_consumers_jun_jul_2026.csv")
PILOT_41_CROSSWALK_CSV = os.path.join(_HERE, "data", "selected_UKSCNO_MSNS.csv")
DOMESTIC_SERVICES_XLSX = os.path.join(_HERE, "data", "Domestic Services with Load Particulars.xlsx")

# Consumers excluded from analysis, with reason. The workbook keeps every
# consumer on record; exclusion happens only here, in code, so it's a
# visible, overridable decision rather than a silent data drop.
EXCLUDED_CONSUMERS = {
    "1424631110003414": "BURUGUPALLI APPARAO - dropped from pilot per decision on 2026-09-22. "
                          "Light investigation showed no clean EV/induction/AC signature (messy, "
                          "unexplained traces) and it separately crosses its 5 kW sanctioned load "
                          "114 times across the period - a different kind of case (possible "
                          "undersized sanctioned load) rather than a clean EV/induction candidate.",
}

# Single bad days to drop for a specific consumer (data anomaly, not a
# reason to exclude the whole consumer). MYTRI INFRA's 19 Aug has a brief
# two-slot spike to 24.4 kW (vs 15 kW sanctioned) that drops right back to
# normal afterward - a one-day anomaly, so only that day is dropped.
CONSUMER_EXCLUDED_DAYS = {
    "1122051212397660": ["2026-08-19"],
}

# MYTRI INFRA's meter was swapped on 24 Jul: old meter (65043099) reports
# real values until 17:00, then goes to zero; new meter (65110232) reports
# zero until 18:30, then picks up real values. Keep the real half from
# each, drop the 90-minute overlap gap in between, for that one day only.
METER_SWAP = {
    "1122051212397660": dict(date="2026-07-24", old_msn=65043099, new_msn=65110232,
                              old_until="17:00", new_from="18:30"),
}

INTERVAL_MIN = 30
DATA_START = "2026-05-01"
DATA_END = "2026-08-31 23:30"

# Placeholder duty cycles for cycling equipment (AC, fridge-when-cycling).
# Not calibrated yet - step 3 (injection test) will fit these per consumer.
DEFAULT_DUTY = {"ac": 0.40, "fridge": 0.35}

# M/A/E cooking-time codes -> clock windows, from the survey's coarse labels
COOKING_WINDOWS = {"M": ("06:00", "10:00"), "A": ("11:00", "15:00"), "E": ("17:00", "22:00")}

OUT_DIR = "out"

OUT_PATH = os.path.join(_HERE, "out")
os.makedirs(os.path.join(OUT_PATH, "heatmaps"), exist_ok=True)
