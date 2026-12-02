# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 18:35:20 2026

@author: sande
"""


# -*- coding: utf-8 -*-
"""
22b_speed_coverage_visualizations.py

Sensitivity of population 15MC coverage to walking
and cycling speeds.

Reads existing results from 22_sensitivity_analysis.py.
Does not recalculate E2SFCA or network distances.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. FILE LOCATIONS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

sensitivity_dir = (
    data_dir
    / "accessibility_results"
    / "sensitivity_analysis"
)

figure_dir = sensitivity_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

summary_file = (
    sensitivity_dir / "sensitivity_summary.csv"
)

if not summary_file.exists():
    raise FileNotFoundError(
        f"Sensitivity summary not found: {summary_file}"
    )


# ============================================================
# 2. SETTINGS
# ============================================================

modes = ["walking", "cycling"]

districts = [
    "Charlois",
    "Hillegersberg-Schiebroek",
]

selected_amenities = [
    "supermarket",
    "primary_school",
    "gp",
]

amenity_labels = {
    "supermarket": "Supermarket",
    "primary_school": "Primary school",
    "gp": "General practitioner",
}

baseline_speeds = {
    "walking": 4.8,
    "cycling": 15.0,
}

speed_values = {
    "walking": [2.4, 3.6, 4.8, 6.0, 7.2],
    "cycling": [7.5, 11.25, 15.0, 18.75, 22.5],
}

# Same contrasting colors as the accessibility graphs.
district_colors = {
    "Charlois": "#0072B2",
    "Hillegersberg-Schiebroek": "#D55E00",
}

line_styles = {
    "walking": "-",
    "cycling": "--",
}

plt.rcParams.update({
    "font.size": 10,
    "pdf.fonttype": 42,
    "savefig.dpi": 250,
})


# ============================================================
# 3. LOAD EXISTING SENSITIVITY RESULTS
# ============================================================

summary = pd.read_csv(summary_file)

required_columns = {
    "parameter",
    "value",
    "mode",
    "level",
    "district",
    "amenity_type",
    "coverage",
}

if not required_columns.issubset(summary.columns):
    raise ValueError(
        "Missing required columns in sensitivity summary."
    )

if not summary["coverage"].dropna().between(0, 1).all():
    raise ValueError(
        "Coverage values must be between 0 and 1."
    )

print("Sensitivity summary loaded.")
print("Rows:", len(summary))


# ============================================================
# 4. CREATE TRAVEL-SPEED COVERAGE FIGURE
# ============================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 7),
    sharey=True,
)

for row, mode in enumerate(modes):

    for col, amenity_type in enumerate(
        selected_amenities
    ):

        ax = axes[row, col]

        for district in districts:

            subset = summary.loc[
                (
                    summary["parameter"]
                    == f"{mode}_speed"
                )
                & (
                    summary["mode"] == mode
                )
                & (
                    summary["level"] == "district"
                )
                & (
                    summary["district"] == district
                )
                & (
                    summary["amenity_type"]
                    == amenity_type
                )
            ].sort_values("value")

            if len(subset) != len(speed_values[mode]):
                raise ValueError(
                    "Unexpected number of speed scenarios: "
                    f"{mode}, {district}, {amenity_type}"
                )

            if not np.allclose(
                subset["value"].to_numpy(dtype=float),
                speed_values[mode],
            ):
                raise ValueError(
                    "Speed scenarios do not match settings: "
                    f"{mode}, {district}, {amenity_type}"
                )

            # Coverage is stored as a fraction (0-1).
            # Convert to percentage (0-100).
            coverage_pct = (
                subset["coverage"] * 100
            )

            ax.plot(
                subset["value"],
                coverage_pct,
                color=district_colors[district],
                linestyle=line_styles[mode],
                marker="o",
                linewidth=2.2,
                markersize=5,
                label=district,
            )

        # Baseline travel speed.
        ax.axvline(
            baseline_speeds[mode],
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.8,
        )

        ax.set_xticks(speed_values[mode])

        ax.set_ylim(0, 105)

        ax.set_title(
            f"{amenity_labels[amenity_type]}"
            f" — {mode.capitalize()}"
        )

        ax.set_xlabel("Travel speed (km/h)")

        if col == 0:
            ax.set_ylabel(
                "Population 15MC coverage (%)"
            )

        ax.grid(
            True,
            axis="y",
            alpha=0.25,
            linewidth=0.7,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


# ============================================================
# 5. SHARED LEGEND
# ============================================================

handles, labels = (
    axes[0, 0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=True,
    bbox_to_anchor=(0.5, 1.02),
)

fig.tight_layout(
    rect=[0, 0, 1, 0.94]
)


# ============================================================
# 6. SAVE FIGURE
# ============================================================

filename = "sensitivity_travel_speeds_15mc_coverage"

fig.savefig(
    figure_dir / f"{filename}.pdf",
    bbox_inches="tight",
)

fig.savefig(
    figure_dir / f"{filename}.png",
    bbox_inches="tight",
    dpi=250,
)

plt.show()

print("\nCoverage sensitivity figure saved.")
print("Location:", figure_dir)
print("Filename:", filename)
