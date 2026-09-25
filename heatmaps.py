import os
"""Step 3: reshape residuals into day x time-of-day grids and plot heatmaps."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loader import build_residuals
from config import OUT_PATH

NAMES = {  # for readable titles only
    "1122051209192170": "N SRINIVASA RAO",
    "1122051212272407": "SHILPA",
    "1122051212327361": "ROLLAND",
    "1122051212397669": "RAJANI",
    "1122051212406289": "APPALA RAJA VARMA",
    "1122051218330035": "RAJEEV KUMAR",
    "1122051218330036": "SANDEEP",
    "1122051326074341": "SMT A AMMAJI",
    "112206A806395345": "NAVYA INFRACON",
    "1424631110003414": "BURUGUPALLI APPARAO",
}

def to_grid(series):
    """residual series (30-min, common days) -> DataFrame[day, slot]"""
    df = series.rename("kw").reset_index()
    df["date"] = df["ts"].dt.normalize()
    df["slot"] = df["ts"].dt.hour * 2 + df["ts"].dt.minute // 30
    return df.pivot(index="date", columns="slot", values="kw")

def plot_heatmap(grid, scno, baseline, cook_bump, out_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    vmax = np.nanpercentile(np.abs(grid.values), 98)
    im = ax.imshow(grid.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    extent=[0, 24, len(grid), 0])
    ax.set_xticks(range(0, 25, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel(f"Day (n={len(grid)}, {grid.index.min().date()} to {grid.index.max().date()})")
    name = NAMES.get(scno, scno)
    ax.set_title(f"{name}  (SCNO ...{scno[-6:]})\nresidual kW = actual - expected "
                 f"(fitted baseline {baseline:.2f} kW, cooktop-window uplift {cook_bump:.2f} kW)")
    cbar = fig.colorbar(im, ax=ax, label="Residual kW (red = more than expected)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

if __name__ == "__main__":
    R, good_days, cons, scales = build_residuals()
    for scno in R.columns:
        grid = to_grid(R[scno])
        out_path = os.path.join(OUT_PATH, "heatmaps", f"{scno[-6:]}.png")
        plot_heatmap(grid, scno, scales.loc[scno, "baseline_kw"], scales.loc[scno, "cook_bump_kw"], out_path)
        print(f"saved {out_path}  (residual range {grid.min().min():.1f} to {grid.max().max():.1f} kW)")
