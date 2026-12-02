
# -*- coding: utf-8 -*-


from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


# ============================================================
# 1. FILE LOCATIONS AND SETTINGS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

accessibility_dir = data_dir / "accessibility_results"

equity_dir = data_dir / "equity_results"
equity_dir.mkdir(parents=True, exist_ok=True)

# Exploratory AFI benchmarks, not a finalized baseline.
reference_fractions = [0.50, 1.00]


# ============================================================
# 2. LOAD AND VALIDATE POPULATION DATA
# ============================================================


# Demographic population weights for group-specific accessibility.
# Missing or suppressed values must remain NaN, not zero.

group_weight_columns = {
    "Age": {
        "0-15": "aantal_inwoners_0_tot_15_jaar_clean",
        "15-25": "aantal_inwoners_15_tot_25_jaar_clean",
        "25-45": "aantal_inwoners_25_tot_45_jaar_clean",
        "45-65": "aantal_inwoners_45_tot_65_jaar_clean",
        "65+": "aantal_inwoners_65_jaar_en_ouder_clean",
    },
    "Cultural background": {
        "Dutch origin": "dutch_background_population",
        "Non-Dutch origin": "other_background_population",
    },
    "WOZ": {
        "Low WOZ": "low_woz_population",
        "Middle WOZ": "middle_woz_population",
        "High WOZ": "high_woz_population",
    },
}

weight_columns = [
    column
    for groups in group_weight_columns.values()
    for column in groups.values()
]

population_fields = [
    "grid_id", "district", "neighborhood", "population"
]

target_full = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)

missing_columns = set(population_fields + weight_columns) - set(target_full.columns)

if missing_columns:
    raise ValueError(
        "Missing demographic columns: "
        + ", ".join(sorted(missing_columns))
    )

target = target_full[population_fields + weight_columns].copy()
del target_full


target["grid_id"] = target["grid_id"].astype("string")

if target["grid_id"].duplicated().any():
    raise ValueError("Duplicate grid IDs in target population.")

if target[
    ["grid_id", "district", "neighborhood", "population"]
].isna().any().any():
    raise ValueError("Missing grid ID, district, neighborhood, or population.")

if not np.isfinite(
    target["population"].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite population values.")

if (target["population"] <= 0).any():
    raise ValueError("Population must be positive for all target cells.")

print("Target grid cells:", len(target))
print("Districts:", target["district"].nunique())
print("Neighborhoods:", target["neighborhood"].nunique())


# ============================================================
# 3. FUNCTIONS
# ============================================================

def calculate_gini(accessibility, population):
    """
    Calculate the population-weighted Gini coefficient.

    Returns NaN when total weighted accessibility is zero.
    """

    accessibility = np.asarray(accessibility, dtype=float)
    population = np.asarray(population, dtype=float)

    if (
        not np.isfinite(accessibility).all()
        or not np.isfinite(population).all()
        or (accessibility < 0).any()
        or (population <= 0).any()
    ):
        raise ValueError("Invalid accessibility or population in Gini.")

    # Sort locations from lowest to highest accessibility.

    order = np.argsort(accessibility, kind="stable")

    accessibility = accessibility[order]
    population = population[order]

    weighted_accessibility = accessibility * population

    weighted_total = weighted_accessibility.sum()

    if weighted_total == 0:
        return np.nan

    # Cumulative population share.

    cumulative_population = np.concatenate((
        [0.0],
        np.cumsum(population) / population.sum(),
    ))

    # Cumulative accessibility share.

    cumulative_accessibility = np.concatenate((
        [0.0],
        np.cumsum(weighted_accessibility) / weighted_total,
    ))

    # Area beneath the Lorenz curve.

    twice_lorenz_area = np.sum(
        np.diff(cumulative_population)
        * (
            cumulative_accessibility[1:]
            + cumulative_accessibility[:-1]
        )
    )

    gini = 1.0 - twice_lorenz_area

    return float(np.clip(gini, 0.0, 1.0))


def calculate_afi(accessibility, population, threshold):
    """
    Calculate the population-weighted Accessibility Fairness Index.

    Returns:
        afi: Accessibility Fairness Index (0 to 1)
        below_pct: Percentage of residents below the threshold

    If the threshold is zero or undefined, returns NaN.
    """

    accessibility = np.asarray(accessibility, dtype=float)
    population = np.asarray(population, dtype=float)

    if threshold <= 0 or not np.isfinite(threshold):
        return np.nan, np.nan

    if (
        not np.isfinite(accessibility).all()
        or (accessibility < 0).any()
        or not np.isfinite(population).all()
        or (population <= 0).any()
    ):
        raise ValueError("Invalid accessibility or population in AFI.")

    # Squared relative accessibility shortfall.

    relative_shortfall_squared = (
        np.maximum(
            0.0,
            (threshold - accessibility) / threshold,
        ) ** 2
    )

    # Population-weighted AFI.

    afi = np.average(
        relative_shortfall_squared,
        weights=population,
    )

    # Percentage of residents below the reference threshold.

    below_pct = 100.0 * np.average(
        accessibility < threshold,
        weights=population,
    )

    return float(afi), float(below_pct)


def load_raw_accessibility(mode):
    """
    Load existing raw E2SFCA accessibility and merge with
    the target population grid.
    """

    raw = pd.read_csv(
        accessibility_dir
        / f"{mode}_accessibility_raw_baseline.csv",
        dtype={"grid_id": "string"},
    )

    amenity_types = [
        column
        for column in raw.columns
        if column != "grid_id"
    ]

    if len(amenity_types) != 21:
        raise ValueError(
            f"Expected 21 amenity types for {mode}."
        )

    if raw["grid_id"].duplicated().any():
        raise ValueError(
            f"Duplicate accessibility grid IDs for {mode}."
        )

    grid = target.merge(
        raw,
        on="grid_id",
        how="left",
        validate="one_to_one",
    ).reset_index(drop=True)

    if len(grid) != len(target):
        raise ValueError(
            f"Grid count mismatch for {mode}."
        )

    values = grid[amenity_types].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            f"Missing, non-finite, or negative raw scores for {mode}."
        )

    return grid, amenity_types


# ============================================================
# 4. GINI USING RAW ACCESSIBILITY
# ============================================================

within_gini_rows = []
between_gini_rows = []

# Store the loaded grid data for AFI.
mode_grids = {}

for mode in ["walking", "cycling"]:

    grid, amenity_types = load_raw_accessibility(mode)

    mode_grids[mode] = (grid, amenity_types)

    neighborhood_mean_rows = []

    # --------------------------------------------------------
    # 4.1 WITHIN-NEIGHBORHOOD GINI
    # --------------------------------------------------------

    for (district, neighborhood), group in grid.groupby(
        ["district", "neighborhood"],
        sort=True,
    ):

        population = group["population"].to_numpy(dtype=float)

        neighborhood_row = {
            "district": district,
            "neighborhood": neighborhood,
            "total_population": population.sum(),
        }

        for amenity in amenity_types:

            accessibility = group[amenity].to_numpy(dtype=float)

            # Inequality between grid cells within a neighborhood.

            gini = calculate_gini(
                accessibility,
                population,
            )

            within_gini_rows.append({
                "mode": mode,
                "district": district,
                "neighborhood": neighborhood,
                "amenity_type": amenity,
                "gini": gini,
            })

            # Population-weighted neighborhood accessibility.
            # Needed for the between-neighborhood Gini.

            neighborhood_row[amenity] = np.average(
                accessibility,
                weights=population,
            )

        neighborhood_mean_rows.append(neighborhood_row)

    neighborhood_means = pd.DataFrame(
        neighborhood_mean_rows
    )

    # --------------------------------------------------------
    # 4.2 BETWEEN-NEIGHBORHOOD GINI
    # --------------------------------------------------------

    for district, group in neighborhood_means.groupby(
        "district",
        sort=True,
    ):

        population = group[
            "total_population"
        ].to_numpy(dtype=float)

        for amenity in amenity_types:

            accessibility = group[
                amenity
            ].to_numpy(dtype=float)

            gini = calculate_gini(
                accessibility,
                population,
            )

            between_gini_rows.append({
                "mode": mode,
                "district": district,
                "amenity_type": amenity,
                "gini": gini,
            })


# ============================================================
# 4.3 SAVE GINI RESULTS
# ============================================================

within_gini = pd.DataFrame(within_gini_rows)
between_gini = pd.DataFrame(between_gini_rows)

assert len(within_gini) == 2 * 13 * 21
assert len(between_gini) == 2 * 2 * 21

# Combined results for both transport modes.

within_gini.to_csv(
    equity_dir / "gini_within_neighborhood_raw.csv",
    index=False,
)

between_gini.to_csv(
    equity_dir / "gini_between_neighborhood_raw.csv",
    index=False,
)

# Mode-specific Gini results.

for mode in ["walking", "cycling"]:

    for level, results, columns in [
        (
            "within_neighborhood",
            within_gini,
            ["district", "neighborhood", "amenity_type"],
        ),
        (
            "between_neighborhood",
            between_gini,
            ["district", "amenity_type"],
        ),
    ]:

        subset = results.loc[
            results["mode"] == mode,
            columns + ["gini"],
        ]

        subset.to_csv(
            equity_dir
            / f"{mode}_{level}_gini_raw_baseline.csv",
            index=False,
        )


# ============================================================
# 4.4 GINI SUMMARY
# ============================================================

print("\nGINI USING RAW ACCESSIBILITY")

for level, results in [
    ("Within-neighborhood", within_gini),
    ("Between-neighborhood", between_gini),
]:

    print(f"\n{level}")

    for mode, group in results.groupby("mode"):

        print(
            f"  {mode}: {len(group)} coefficients, "
            f"undefined={group['gini'].isna().sum()}, "
            f"median defined Gini={group['gini'].median():.4f}"
        )


# ============================================================
# 5. AFI USING RAW ACCESSIBILITY
# ============================================================

# For each amenity type and transport mode, calculate
# the population-weighted mean raw E2SFCA accessibility
# across BOTH districts.
#
# The threshold is:
#
# threshold = reference_fraction * study_area_mean
#
# This is a relative benchmark, not an externally
# validated accessibility sufficiency standard.

reference_rows = []
neighborhood_afi_rows = []
district_afi_rows = []

for mode, (grid, amenity_types) in mode_grids.items():

    all_population = grid[
        "population"
    ].to_numpy(dtype=float)

    neighborhood_groups = list(
        grid.groupby(
            ["district", "neighborhood"],
            sort=True,
        )
    )

    district_groups = list(
        grid.groupby(
            "district",
            sort=True,
        )
    )

    for amenity in amenity_types:

        all_scores = grid[
            amenity
        ].to_numpy(dtype=float)

        reference_mean = np.average(
            all_scores,
            weights=all_population,
        )

        for fraction in reference_fractions:

            threshold_raw = fraction * reference_mean

            # ------------------------------------------------
            # 5.1 SAVE REFERENCE THRESHOLDS
            # ------------------------------------------------

            reference_rows.append({
                "mode": mode,
                "amenity_type": amenity,
                "reference_fraction": fraction,
                "study_area_mean_raw": reference_mean,
                "threshold_raw": threshold_raw,
            })

            # ------------------------------------------------
            # 5.2 NEIGHBORHOOD AFI
            # ------------------------------------------------

            for (district, neighborhood), group in neighborhood_groups:

                idx = group.index.to_numpy()

                population = group[
                    "population"
                ].to_numpy(dtype=float)

                afi, below_pct = calculate_afi(
                    all_scores[idx],
                    population,
                    threshold_raw,
                )

                neighborhood_afi_rows.append({
                    "mode": mode,
                    "district": district,
                    "neighborhood": neighborhood,
                    "amenity_type": amenity,
                    "reference_fraction": fraction,
                    "threshold_raw": threshold_raw,
                    "afi": afi,
                    "population_below_pct": below_pct,
                })

            # ------------------------------------------------
            # 5.3 DISTRICT AFI
            # ------------------------------------------------

            for district, group in district_groups:

                idx = group.index.to_numpy()

                population = group[
                    "population"
                ].to_numpy(dtype=float)

                afi, below_pct = calculate_afi(
                    all_scores[idx],
                    population,
                    threshold_raw,
                )

                district_afi_rows.append({
                    "mode": mode,
                    "district": district,
                    "amenity_type": amenity,
                    "reference_fraction": fraction,
                    "threshold_raw": threshold_raw,
                    "afi": afi,
                    "population_below_pct": below_pct,
                })


# ============================================================
# 5.4 SAVE AFI RESULTS
# ============================================================

references = pd.DataFrame(reference_rows)
neighborhood_afi = pd.DataFrame(neighborhood_afi_rows)
district_afi = pd.DataFrame(district_afi_rows)

assert len(references) == 2 * 21 * len(reference_fractions)
assert len(neighborhood_afi) == 2 * 13 * 21 * len(reference_fractions)
assert len(district_afi) == 2 * 2 * 21 * len(reference_fractions)

references.to_csv(
    equity_dir / "afi_reference_thresholds_raw.csv",
    index=False,
)

neighborhood_afi.to_csv(
    equity_dir / "afi_neighborhood_raw.csv",
    index=False,
)

district_afi.to_csv(
    equity_dir / "afi_district_raw.csv",
    index=False,
)


# ============================================================
# 5.5 AFI SUMMARY
# ============================================================

print("\nAFI USING RAW ACCESSIBILITY")

print(
    "Thresholds: 50% and 100% of the study-area mean, "
    "per amenity and mode."
)

print(
    "These are provisional relative benchmarks, "
    "NOT a finalized baseline."
)

for level, results in [
    ("Neighborhood", neighborhood_afi),
    ("District", district_afi),
]:

    print(f"\n{level} AFI")

    summary = (
        results.groupby(
            ["mode", "reference_fraction"]
        )
        .agg(
            median_afi=("afi", "median"),
            median_population_below_pct=(
                "population_below_pct",
                "median",
            ),
            undefined_afi=(
                "afi",
                lambda series: series.isna().sum(),
            ),
        )
        .round(4)
    )

    print(summary.to_string())


# ============================================================
# 6. GROUP-SPECIFIC DISTRICT ACCESSIBILITY
# ============================================================

# Group-specific accessibility is calculated at district level
# using raw E2SFCA scores and population-group weights.
# Group-specific AFI is not included.

# Full results are also normalized for visualization using the
# study-area minimum and maximum for each amenity and mode.

group_accessibility_rows = []
group_coverage_rows = []

for mode, (grid, amenity_types) in mode_grids.items():

    mode_minimums = grid[amenity_types].min()
    mode_maximums = grid[amenity_types].max()

    for district, district_grid in grid.groupby("district"):

        district_population = district_grid["population"].sum()

        for dimension, groups in group_weight_columns.items():

            for group_name, weight_column in groups.items():

                weights = district_grid[weight_column].to_numpy(dtype=float)
                available = np.isfinite(weights)

                if (weights[available] < 0).any():
                    raise ValueError(
                        f"Negative group population: {district}, {group_name}"
                    )

                group_population = weights[available].sum()

                population_with_data = district_grid.loc[
                    available, "population"
                ].sum()

                coverage_pct = (
                    100 * population_with_data / district_population
                )

                group_coverage_rows.append({
                    "mode": mode,
                    "district": district,
                    "dimension": dimension,
                    "group": group_name,
                    "group_population": group_population,
                    "cells_with_data": available.sum(),
                    "population_with_data_pct": coverage_pct,
                })

                for amenity in amenity_types:

                    if group_population > 0:

                        accessibility = district_grid[
                            amenity
                        ].to_numpy(dtype=float)

                        mean_raw = np.average(
                            accessibility[available],
                            weights=weights[available],
                        )

                        minimum = mode_minimums[amenity]
                        maximum = mode_maximums[amenity]

                        if maximum > minimum:
                            mean_normalized = (
                                (mean_raw - minimum) / (maximum - minimum)
                            )
                        else:
                            mean_normalized = np.nan

                    else:
                        mean_raw = np.nan
                        mean_normalized = np.nan

                    group_accessibility_rows.append({
                        "mode": mode,
                        "district": district,
                        "dimension": dimension,
                        "group": group_name,
                        "amenity_type": amenity,
                        "accessibility_raw": mean_raw,
                        "accessibility_normalized": mean_normalized,
                    })


# ============================================================
# 6.1 SAVE GROUP-SPECIFIC ACCESSIBILITY
# ============================================================

group_accessibility = pd.DataFrame(group_accessibility_rows)
group_coverage = pd.DataFrame(group_coverage_rows)

assert len(group_accessibility) == 2 * 2 * 21 * 10
assert len(group_coverage) == 2 * 2 * 10

group_accessibility.to_csv(
    equity_dir / "group_specific_accessibility_scores.csv",
    index=False,
)

# Demographic coverage is the same for walking and cycling.
group_coverage = group_coverage.loc[
    group_coverage["mode"] == "walking"
].drop(columns="mode")

group_coverage.to_csv(
    equity_dir / "group_specific_data_coverage.csv",
    index=False,
)


# ============================================================
# 6.2 CALCULATE GROUP ACCESSIBILITY DIFFERENCES
# ============================================================

# Positive difference = first group has greater accessibility.
# Negative difference = second group has greater accessibility.

group_difference_pairs = {
    "Age": ("65+", "0-15"),
    "Cultural background": ("Dutch origin", "Non-Dutch origin"),
    "WOZ": ("High WOZ", "Low WOZ"),
}

difference_rows = []

comparison_keys = ["mode", "district", "amenity_type"]

for dimension, (first_group, second_group) in group_difference_pairs.items():

    selected = group_accessibility.loc[
        group_accessibility["dimension"] == dimension
    ]

    first = selected.loc[
        selected["group"] == first_group
    ]

    second = selected.loc[
        selected["group"] == second_group
    ]

    compared = first.merge(
        second,
        on=comparison_keys,
        suffixes=("_first", "_second"),
        validate="one_to_one",
    )

    if len(compared) != 2 * 2 * 21:
        raise ValueError(
            f"Incomplete comparison for {dimension}"
        )

    for row in compared.itertuples(index=False):

        difference_rows.append({
            "mode": row.mode,
            "district": row.district,
            "dimension": dimension,
            "amenity_type": row.amenity_type,
            "first_group": first_group,
            "second_group": second_group,
            "difference_raw": (
                row.accessibility_raw_first
                - row.accessibility_raw_second
            ),
            "difference_normalized": (
                row.accessibility_normalized_first
                - row.accessibility_normalized_second
            ),
        })

group_differences = pd.DataFrame(difference_rows)

assert len(group_differences) == 2 * 2 * 21 * 3

group_differences.to_csv(
    equity_dir / "group_specific_accessibility_differences.csv",
    index=False,
)


# ============================================================
# 6.3 GROUP-SPECIFIC ACCESSIBILITY SUMMARY
# ============================================================

print("\nGROUP-SPECIFIC DISTRICT ACCESSIBILITY")

print("Group accessibility scores:", len(group_accessibility))
print("Group accessibility differences:", len(group_differences))

print("\nDemographic data coverage:")
print(
    group_coverage[
        ["district", "dimension", "group", "population_with_data_pct"]
    ].round(1).to_string(index=False)
)

print("\nDifference directions:")
for dimension, (first_group, second_group) in group_difference_pairs.items():
    print(f"{dimension}: {first_group} minus {second_group}")


# ============================================================
# 7. COMPLETE
# ============================================================

print("\nEQUITY ANALYSIS COMPLETE")
print("Results saved to:", equity_dir)
