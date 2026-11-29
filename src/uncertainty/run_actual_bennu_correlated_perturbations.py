
from pathlib import Path

import numpy as np
import pandas as pd

from src.mineral_estimation.nnls_unmixing import estimate_abundances


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "uncertainty"

UNCERTAINTY_FILE = DATA_DIR / "scil3a_radiance_with_uncertainty.csv"

TRIALS = 500
SEED = 42
CORRELATIONS = [0.0, 0.5, 0.9]

RANGES = {
    "1.8-4.0": (1.8, 4.0),
    "1.8-3.7": (1.8, 3.7),
}

MINERAL_NAMES = ["calcite", "magnetite", "olivine", "serpentine"]


def generate_ar1_noise(rng, size, rho):
    """Generate unit-variance AR(1) noise."""
    noise = np.empty(size, dtype=float)
    innovations = rng.normal(size=size)

    noise[0] = innovations[0]

    for i in range(1, size):
        noise[i] = (
            rho * noise[i - 1]
            + np.sqrt(1.0 - rho ** 2) * innovations[i]
        )

    return noise


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    wavelengths = np.load(DATA_DIR / "common_wavelengths.npy")
    spectrum = np.load(DATA_DIR / "common_bennu_spectrum.npy")
    endmembers = np.load(DATA_DIR / "mineral_endmembers.npy")
    valid_mask = np.load(DATA_DIR / "common_valid_wavelength_mask.npy")

    uncertainty_df = pd.read_csv(UNCERTAINTY_FILE)

    required_columns = {
        "wavelength_um",
        "radiance_uncertainty",
        "radiance",
    }
    if not required_columns.issubset(uncertainty_df.columns):
        raise ValueError("Required uncertainty CSV columns are missing.")

    uncertainty_wavelengths = uncertainty_df["wavelength_um"].to_numpy()
    radiance = uncertainty_df["radiance"].to_numpy()
    radiance_uncertainty = uncertainty_df[
        "radiance_uncertainty"
    ].to_numpy()

    indices = np.abs(
        wavelengths[:, None] - uncertainty_wavelengths[None, :]
    ).argmin(axis=1)

    wavelength_differences = np.abs(
        wavelengths - uncertainty_wavelengths[indices]
    )

    if np.max(wavelength_differences) > 1e-6:
        raise ValueError("Some Bennu wavelengths could not be matched.")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Uncertainty wavelength matching is not unique.")

    relative_uncertainty = (
        radiance_uncertainty[indices] / np.abs(radiance[indices])
    )

    perturbation_scale = np.abs(spectrum) * relative_uncertainty

    print("CORRELATED BENNU I/F PERTURBATION EXPERIMENT")
    print("Matched channels:", len(indices))
    print("Maximum wavelength difference:", np.max(wavelength_differences))
    print(
        "Mean relative uncertainty (%):",
        np.mean(relative_uncertainty) * 100
    )
    print("Trials per scenario:", TRIALS)

    rng = np.random.default_rng(SEED)

    trial_rows = []
    summary_rows = []

    for range_name, (lower, upper) in RANGES.items():

        range_mask = (
            (wavelengths >= lower)
            & (wavelengths <= upper)
            & valid_mask
        )

        if not np.any(range_mask):
            raise ValueError(f"No valid channels in range {range_name}.")

        baseline_coefficients, baseline_reconstruction = estimate_abundances(
            spectrum, endmembers, range_mask
        )

        baseline_residual = (
            spectrum[range_mask] - baseline_reconstruction[range_mask]
        )
        baseline_rmse = np.sqrt(np.mean(baseline_residual ** 2))

        print(f"\nWAVELENGTH RANGE: {range_name} um")
        print("Usable channels:", np.sum(range_mask))
        print("Baseline RMSE:", baseline_rmse)

        for rho in CORRELATIONS:

            coefficient_trials = []
            reconstruction_trials = []
            reconstruction_change_values = []

            for trial in range(TRIALS):

                standardized_noise = generate_ar1_noise(
                    rng, len(spectrum), rho
                )

                perturbed_spectrum = (
                    spectrum + standardized_noise * perturbation_scale
                )

                coefficients, reconstruction = estimate_abundances(
                    perturbed_spectrum,
                    endmembers,
                    range_mask
                )

                residual = (
                    perturbed_spectrum[range_mask]
                    - reconstruction[range_mask]
                )
                perturbed_rmse = np.sqrt(np.mean(residual ** 2))

                reconstruction_change = (
                    reconstruction[range_mask]
                    - baseline_reconstruction[range_mask]
                )
                reconstruction_change_rmse = np.sqrt(
                    np.mean(reconstruction_change ** 2)
                )

                coefficient_trials.append(coefficients)
                reconstruction_trials.append(reconstruction[range_mask])
                reconstruction_change_values.append(
                    reconstruction_change_rmse
                )

                trial_rows.append({
                    "wavelength_range": range_name,
                    "rho": rho,
                    "trial": trial + 1,
                    "calcite": coefficients[0],
                    "magnetite": coefficients[1],
                    "olivine": coefficients[2],
                    "serpentine": coefficients[3],
                    "perturbed_rmse": perturbed_rmse,
                    "reconstruction_change_rmse":
                        reconstruction_change_rmse,
                })

            coefficient_trials = np.asarray(coefficient_trials)
            reconstruction_trials = np.asarray(reconstruction_trials)

            reconstruction_spread = np.sqrt(
                np.mean(np.var(reconstruction_trials, axis=0))
            )

            row = {
                "wavelength_range": range_name,
                "rho": rho,
                "trials": TRIALS,
                "baseline_rmse": baseline_rmse,
                "mean_reconstruction_change_rmse": np.mean(
                    reconstruction_change_values
                ),
                "reconstruction_spread_rms": reconstruction_spread,
            }

            print(f"\nCorrelation rho = {rho}")

            for i, mineral in enumerate(MINERAL_NAMES):
                values = coefficient_trials[:, i]

                row[f"{mineral}_mean"] = np.mean(values)
                row[f"{mineral}_std"] = np.std(values, ddof=1)
                row[f"{mineral}_zero_fraction"] = np.mean(values == 0)

                print(
                    f"{mineral}: mean={np.mean(values):.8f}, "
                    f"std={np.std(values, ddof=1):.8f}, "
                    f"zero fraction={np.mean(values == 0):.3f}"
                )

            print(
                "Mean reconstruction change RMSE:",
                row["mean_reconstruction_change_rmse"]
            )
            print("Reconstruction spread RMS:", reconstruction_spread)

            summary_rows.append(row)

    trial_path = (
        RESULTS_DIR / "actual_bennu_correlated_perturbation_trials.csv"
    )
    summary_path = (
        RESULTS_DIR / "actual_bennu_correlated_perturbation_summary.csv"
    )

    pd.DataFrame(trial_rows).to_csv(trial_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print("\nExperiment completed.")
    print("Trial results:", trial_path)
    print("Summary results:", summary_path)
    print(
        "Reminder: correlation values are hypothetical scenarios; "
        "results are not calibrated confidence intervals."
    )


if __name__ == "__main__":
    main()
