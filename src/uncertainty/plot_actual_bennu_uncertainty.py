
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "uncertainty"
DATA = ROOT / "data" / "processed"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

MINERALS = ["calcite", "magnetite", "olivine", "serpentine"]
STABLE_MINERALS = ["calcite", "magnetite", "serpentine"]


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", FIGURES / filename)


# --------------------------------------------------
# Load verified experiment results
# --------------------------------------------------

correlated = pd.read_csv(
    RESULTS / "actual_bennu_correlated_perturbation_summary.csv"
)

independent = pd.read_csv(
    RESULTS / "actual_bennu_exploratory_if_perturbation_summary.csv"
)

missing = pd.read_csv(
    RESULTS / "actual_bennu_missing_band_sensitivity.csv"
)

systematic = pd.read_csv(
    RESULTS / "actual_bennu_systematic_sensitivity.csv"
)

radiance = pd.read_csv(
    DATA / "scil3a_radiance_with_uncertainty.csv"
)


# Baseline coefficients from the independently verified
# exploratory I/F experiment summary.
baseline = (
    independent[independent["wavelength_range_um"] == "1.8-4.0"]
    .set_index("mineral")["baseline_coefficient"]
    .to_dict()
)


# --------------------------------------------------
# FIGURE 1: Relative coefficient variability vs rho
# --------------------------------------------------

plt.figure(figsize=(9, 6))

for wavelength_range in ["1.8-4.0", "1.8-3.7"]:
    subset = correlated[
        correlated["wavelength_range"] == wavelength_range
    ].sort_values("rho")

    for mineral in STABLE_MINERALS:
        baseline_value = (
            independent[
                (independent["wavelength_range_um"] == wavelength_range)
                & (independent["mineral"] == mineral)
            ]["baseline_coefficient"].iloc[0]
        )

        variability = (
            subset[f"{mineral}_std"] / baseline_value
        ) * 100

        plt.plot(
            subset["rho"],
            variability,
            marker="o",
            label=f"{mineral}, {wavelength_range} µm"
        )

plt.xlabel("Assumed AR(1) correlation (rho)")
plt.ylabel("Coefficient standard deviation (% of baseline)")
plt.title("Mineral Coefficient Variability Under Correlated Perturbations")
plt.grid(True, alpha=0.3)
plt.legend()
save_figure("correlated_coefficient_variability.png")


# --------------------------------------------------
# FIGURE 2: Olivine nonzero frequency vs rho
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for wavelength_range in ["1.8-4.0", "1.8-3.7"]:
    subset = correlated[
        correlated["wavelength_range"] == wavelength_range
    ].sort_values("rho")

    plt.plot(
        subset["rho"],
        (1 - subset["olivine_zero_fraction"]) * 100,
        marker="o",
        label=f"{wavelength_range} µm"
    )

plt.xlabel("Assumed AR(1) correlation (rho)")
plt.ylabel("Trials with nonzero olivine coefficient (%)")
plt.title("Olivine Active-Set Frequency Under Correlated Perturbations")
plt.ylim(-2, 105)
plt.grid(True, alpha=0.3)
plt.legend()
save_figure("olivine_nonzero_frequency.png")


# --------------------------------------------------
# FIGURE 3: Missing-band coefficient sensitivity
# --------------------------------------------------

plt.figure(figsize=(10, 6))

x = np.arange(len(missing))
width = 0.22

for i, mineral in enumerate(STABLE_MINERALS):
    changes = (
        missing[f"{mineral}_change"].to_numpy()
        / baseline[mineral]
        * 100
    )
    plt.bar(
        x + (i - 1) * width,
        changes,
        width,
        label=mineral
    )

scenario_labels = [
    "Hydration region",
    "Serpentine splice region",
    "Long-wavelength region",
    "All three regions"
]

plt.xticks(x, scenario_labels, rotation=15, ha="right")
plt.ylabel("Coefficient change from baseline (%)")
plt.title("Coefficient Sensitivity to Wavelength Exclusion")
plt.axhline(0, linewidth=0.8)
plt.grid(axis="y", alpha=0.3)
plt.legend()
save_figure("missing_band_coefficient_sensitivity.png")


# --------------------------------------------------
# FIGURE 4 and 5: Systematic perturbations
# --------------------------------------------------

for perturbation_type, filename, title, xlabel in [
    (
        "offset",
        "additive_offset_sensitivity.png",
        "Coefficient Sensitivity to Additive Offsets",
        "Added radiance-factor offset"
    ),
    (
        "scaling",
        "multiplicative_scaling_sensitivity.png",
        "Coefficient Sensitivity to Multiplicative Scaling",
        "Multiplicative scaling factor"
    )
]:
    subset = systematic[
        systematic["perturbation"] == perturbation_type
    ].sort_values("parameter_value")

    plt.figure(figsize=(9, 6))

    for mineral in MINERALS:
        if baseline[mineral] == 0:
            continue

        percentage_change = (
            (subset[mineral] - baseline[mineral])
            / baseline[mineral]
        ) * 100

        plt.plot(
            subset["parameter_value"],
            percentage_change,
            marker="o",
            label=mineral
        )

    plt.xlabel(xlabel)
    plt.ylabel("Coefficient change from baseline (%)")
    plt.title(title)
    plt.axhline(0, linewidth=0.8)
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(filename)


# --------------------------------------------------
# FIGURE 6: SCIL3A relative radiance uncertainty
# --------------------------------------------------

radiance = radiance.sort_values("wavelength_um").copy()

radiance["relative_uncertainty_percent"] = (
    radiance["relative_uncertainty"] * 100
)

radiance["rolling_median"] = (
    radiance["relative_uncertainty_percent"]
    .rolling(window=31, center=True, min_periods=1)
    .median()
)

plt.figure(figsize=(11, 5))

plt.plot(
    radiance["wavelength_um"],
    radiance["relative_uncertainty_percent"],
    linewidth=0.8,
    alpha=0.45,
    label="Channel relative uncertainty"
)

plt.plot(
    radiance["wavelength_um"],
    radiance["rolling_median"],
    linewidth=2,
    label="31-channel rolling median"
)

plt.xlim(0.39, 4.35)
plt.xlabel("Wavelength (µm)")
plt.ylabel("Relative radiance uncertainty (%)")
plt.title("SCIL3A Relative Radiance Uncertainty Across Wavelength")
plt.grid(True, alpha=0.3)
plt.legend()
save_figure("scil3a_relative_radiance_uncertainty.png")


# --------------------------------------------------
# FIGURE 7: Reconstruction spread vs correlation
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for wavelength_range in ["1.8-4.0", "1.8-3.7"]:
    subset = correlated[
        correlated["wavelength_range"] == wavelength_range
    ].sort_values("rho")

    plt.plot(
        subset["rho"],
        subset["reconstruction_spread_rms"],
        marker="o",
        label=f"{wavelength_range} µm"
    )

plt.xlabel("Assumed AR(1) correlation (rho)")
plt.ylabel("Reconstruction spread RMS")
plt.title("Reconstruction Variability Under Correlated Perturbations")
plt.grid(True, alpha=0.3)
plt.legend()
save_figure("correlated_reconstruction_spread.png")


print("\nAll uncertainty figures generated.")
print("Figure directory:", FIGURES)