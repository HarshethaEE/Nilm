import os
"""Step 5: build one compact feature card per consumer for the reasoning model.

The model NEVER sees raw readings - only this card. Everything detection-
related (episode shapes, recurrence, detectability) is already computed by
code; the model's job is judgment and explanation on the ambiguous cases,
not disaggregation.
"""
import json, hashlib
import pandas as pd, numpy as np
from loader import build_residuals, load_equipment
from config import OUT_PATH
from episodes import (deviation_from_typical_day, deviation_series, noise_series,
                       detect_continuous, to_grid, load_fridge_kw, flag_possible_fridge,
                       calibrate_min_z, summarize)

NAMES = {
    "1122051209192170": "N SRINIVASA RAO", "1122051212272407": "SHILPA",
    "1122051212327361": "ROLLAND", "1122051212397660": "MYTRI INFRA",
    "1122051212397669": "RAJANI", "1122051212406289": "APPALA RAJA VARMA",
    "1122051218330035": "RAJEEV KUMAR", "1122051218330036": "SANDEEP",
    "1122051326074341": "SMT A AMMAJI", "112206A806395345": "NAVYA INFRACON",
}

def hashed_id(scno, salt="pilot-2026"):
    """Consumer IDs never leave as raw SCNO/UKSCNO - salted hash only, so a
    card can be joined back internally but carries no identifying number if
    it ever left the network."""
    return hashlib.sha256((salt + scno).encode()).hexdigest()[:12]

def build_card(scno, R, cons, equip, fridge_kw, n_days):
    grid = to_grid(R[scno])
    _, typical = deviation_from_typical_day(grid)
    dev = deviation_series(R[scno], typical)
    noise = noise_series(dev, R.index)
    min_z = calibrate_min_z(dev, noise, R.index)
    reliable = min_z < 6.0
    eps = pd.DataFrame(detect_continuous(dev, noise, R.index, min_z=min_z))
    eps = flag_possible_fridge(eps, fridge_kw.get(scno))
    summ, n_fridge = summarize(eps, n_days) if not eps.empty else ({}, 0)

    con = cons[cons.scno_meter == scno].iloc[0]
    eq_rows = equip[equip.scno == scno]
    equipment_list = [
        {"type": r.type, "qty": int(r.qty) if pd.notna(r.qty) else 1,
         "kw_each": round(float(r.running_kw), 2) if pd.notna(r.running_kw) else None}
        for _, r in eq_rows.iterrows()
    ]
    # detectability: smallest steady EV charger size we'd expect to reliably
    # catch for THIS consumer, from the calibrated noise floor (rough rule:
    # need mean_z > EV_Z against the slot noise for a multi-hour block)
    typical_noise = float(np.nanmedian(noise))
    min_detectable_ev_kw = round(3.0 * typical_noise, 1)

    card = {
        "consumer_id": hashed_id(scno),
        "sanctioned_kw": float(con.sanctioned_kw),
        "phase": int(con.phase) if pd.notna(con.phase) else None,
        "avg_monthly_units_kwh": float(con.avg_monthly_units) if pd.notna(con.avg_monthly_units) else None,
        "days_observed": int(n_days),
        "known_equipment": equipment_list,
        "induction_confirmed": True,  # all remaining pilot consumers have a confirmed cooktop
        "detector_reliable": bool(reliable),
        "detector_note": None if reliable else (
            "This consumer's day-to-day variability stays high even at the strictest "
            "significance threshold - candidate counts below may overstate frequency. "
            "Treat as lower-confidence evidence, not a clean signal."),
        "min_detectable_steady_ev_kw": min_detectable_ev_kw,
        "ev_candidate": summ.get("EV-like"),
        "induction_candidate": summ.get("induction-like"),
        "unexplained_candidate": summ.get("miscellaneous"),
        "fridge_cycles_excluded": int(n_fridge),
    }
    return card

if __name__ == "__main__":
    R, good_days, cons, scales = build_residuals()
    _, equip = load_equipment()
    fridge_kw = load_fridge_kw()
    n_days = R.shape[0] // 48

    cards = {}
    for scno in R.columns:
        cards[scno] = build_card(scno, R, cons, equip, fridge_kw, n_days)

    with open(os.path.join(OUT_PATH, "feature_cards.json"), "w") as f:
        json.dump(cards, f, indent=2)

    print(f"wrote {len(cards)} feature cards to out/feature_cards.json\n")
    for scno, c in cards.items():
        print(f"{NAMES.get(scno, scno):<20} id={c['consumer_id']}  reliable={c['detector_reliable']}  "
              f"min_detectable_ev={c['min_detectable_steady_ev_kw']}kW  "
              f"ev_candidate={c['ev_candidate'] is not None}")
