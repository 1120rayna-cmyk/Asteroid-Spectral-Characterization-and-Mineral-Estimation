
from pathlib import Path

import numpy as np
import pandas as pd

from src.mineral_estimation.nnls_unmixing import estimate_abundances


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "uncertainty"

RESULTS.mkdir(parents=True, exist_ok=True)

MINERALS = ["calcite", "magnetite", "olivine", "serpentine"]

WAVELENGTH_RANGES = {
    "1.8-4.0": (1.8, 4.0),
    "1.8-3.7": (1.8, 3.7),
}

# Hypothetical relative perturbation levels.
PERTURBATION_LEVELS = [0.001, 0.005, 0.01]

TRIALS = 500
SEED = 42


def reconstruction_rmse(observed, reconstructed, mask):
    residual = observed[mask] - reconstructed[mask]
    return float(np.sqrt(np.mean(residual ** 2)))


def main():
    rng = np.random.default_rng(SEED)

    spectrum = np.load(DATA / "common_bennu_spectrum.npy")
    wavelengths = np.load(DATA / "common_wavelengths.npy")
    endmembers = np.load(DATA / "mineral_endmembers.npy")
    valid_mask = np.load(DATA / "common_valid_wavelength_mask.npy")

    print("ACTUAL BENNU ENDMEMBER SENSITIVITY")
    print("Spectrum shape:", spectrum.shape)
    print("Endmember matrix shape:", endmembers.shape)
    print("Trials per level:", TRIALS)

    all_results = []

    for range_name, (low, high) in WAVELENGTH_RANGES.items():

        mask = (
            valid_mask
            & (wavelengths >= low)
            & (wavelengths <= high)
        )

        baseline_coefficients, baseline_reconstruction = (
            estimate_abundances(spectrum, endmembers, mask)
        )

        baseline_rmse = reconstruction_rmse(
            spectrum, baseline_reconstruction, mask
        )

        print(f"\nWAVELENGTH RANGE: {range_name} um")
        print("Usable channels:", int(mask.sum()))
        print("Baseline RMSE:", baseline_rmse)

        print("Baseline coefficients:")
        for mineral, value in zip(MINERALS, baseline_coefficients):
            print(f"  {mineral}: {value:.10f}")

        for level in PERTURBATION_LEVELS:

            trial_coefficients = []
            reconstruction_changes = []
            trial_rmses = []

            for trial in range(TRIALS):

                # Independent multiplicative perturbations of
                # individual endmember matrix entries.
                noise = rng.normal(
                    loc=0.0,
                    scale=level,
                    size=endmembers.shape
                )

                perturbed_endmembers = endmembers * (1.0 + noise)

                # Avoid negative endmember reflectance values.
                perturbed_endmembers = np.maximum(
                    perturbed_endmembers, 0.0
                )

                coefficients, reconstruction = estimate_abundances(
                    spectrum,
                    perturbed_endmembers,
                    mask
                )

                trial_coefficients.append(coefficients)

                reconstruction_change = (
                    reconstruction[mask]
                    - baseline_reconstruction[mask]
                )

                reconstruction_changes.append(
                    np.sqrt(np.mean(reconstruction_change ** 2))
                )

                trial_rmses.append(
                    reconstruction_rmse(
                        spectrum, reconstruction, mask
                    )
                )

                row = {
                    "wavelength_range": range_name,
                    "perturbation_level": level,
                    "trial": trial + 1,
                    "perturbed_rmse": trial_rmses[-1],
                    "reconstruction_change_rmse":
                        reconstruction_changes[-1],
                }

                for mineral, value in zip(
                    MINERALS, coefficients
                ):
                    row[mineral] = float(value)

                all_results.append(row)

            trial_coefficients = np.asarray(trial_coefficients)

            print(f"\nRelative perturbation: {level * 100:.2f}%")

            for i, mineral in enumerate(MINERALS):
                values = trial_coefficients[:, i]

                print(
                    f"{mineral}: "
                    f"mean={values.mean():.8f}, "
                    f"std={values.std(ddof=1):.8f}, "
                    f"zero fraction={(values == 0).mean():.3f}"
                )

            print(
                "Mean reconstruction change RMSE:",
                float(np.mean(reconstruction_changes))
            )

            print(
                "Mean perturbed-spectrum RMSE:",
                float(np.mean(trial_rmses))
            )

    trials_df = pd.DataFrame(all_results)

    trials_path = (
        RESULTS / "actual_bennu_endmember_sensitivity_trials.csv"
    )

    trials_df.to_csv(trials_path, index=False)

    summary_rows = []

    for (range_name, level), group in trials_df.groupby(
        ["wavelength_range", "perturbation_level"],
        sort=True
    ):

        for mineral in MINERALS:
            values = group[mineral].to_numpy()

            summary_rows.append({
                "wavelength_range": range_name,
                "perturbation_level": level,
                "trials": len(group),
                "mineral": mineral,
                "mean_coefficient": values.mean(),
                "coefficient_std": values.std(ddof=1),
                "zero_fraction": (values == 0).mean(),
                "mean_perturbed_rmse": group[
                    "perturbed_rmse"
                ].mean(),
                "mean_reconstruction_change_rmse": group[
                    "reconstruction_change_rmse"
                ].mean(),
            })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        RESULTS / "actual_bennu_endmember_sensitivity_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\nEndmember sensitivity experiment completed.")
    print("Trials:", trials_path)
    print("Summary:", summary_path)
    print(
        "Reminder: perturbation levels are hypothetical, "
        "not measured endmember uncertainties."
    )


if __name__ == "__main__":
    main()
