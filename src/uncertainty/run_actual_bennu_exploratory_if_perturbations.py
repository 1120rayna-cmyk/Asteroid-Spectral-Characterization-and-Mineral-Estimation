
import csv
from pathlib import Path

import numpy as np

from src.mineral_estimation.nnls_unmixing import (
    estimate_abundances,
    MINERAL_NAMES,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "uncertainty"

UNCERTAINTY_FILE = (
    DATA_DIR / "scil3a_radiance_with_uncertainty.csv"
)

REPEATS = 500
RANDOM_SEED = 42
WAVELENGTH_RANGES = [
    ("1.8-4.0", 1.8, 4.0),
    ("1.8-3.7", 1.8, 3.7),
]


def load_relative_uncertainty(wavelengths):
    """Match SCIL3A relative uncertainty to the I/F wavelength grid."""

    uncertainty_wavelengths = []
    relative_uncertainties = []

    with open(UNCERTAINTY_FILE, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            uncertainty_wavelengths.append(
                float(row["wavelength_um"])
            )
            relative_uncertainties.append(
                float(row["relative_uncertainty"])
            )

    uncertainty_wavelengths = np.asarray(
        uncertainty_wavelengths, dtype=float
    )
    relative_uncertainties = np.asarray(
        relative_uncertainties, dtype=float
    )

    indices = np.argmin(
        np.abs(
            wavelengths[:, None]
            - uncertainty_wavelengths[None, :]
        ),
        axis=1,
    )

    differences = np.abs(
        wavelengths - uncertainty_wavelengths[indices]
    )

    if np.max(differences) > 1e-6:
        raise ValueError(
            "Some I/F wavelengths do not have a sufficiently "
            "close SCIL3A uncertainty match."
        )

    if len(np.unique(indices)) != len(indices):
        raise ValueError(
            "Multiple I/F wavelengths matched the same "
            "SCIL3A uncertainty channel."
        )

    matched = relative_uncertainties[indices]

    if not np.all(np.isfinite(matched)):
        raise ValueError("Non-finite relative uncertainty values.")

    if np.any(matched < 0):
        raise ValueError("Negative relative uncertainty values.")

    print("Matched uncertainty channels:", len(indices))
    print("Maximum wavelength difference:", np.max(differences))
    print(
        "Mean matched relative uncertainty (%):",
        np.mean(matched) * 100,
    )

    return matched


def calculate_rmse(observed, reconstructed):
    return float(
        np.sqrt(np.mean((observed - reconstructed) ** 2))
    )


def main():
    print("=" * 65)
    print("EXPLORATORY BENNU I/F UNCERTAINTY SENSITIVITY")
    print("=" * 65)

    spectrum = np.load(
        DATA_DIR / "common_bennu_spectrum.npy"
    )
    wavelengths = np.load(
        DATA_DIR / "common_wavelengths.npy"
    )
    endmembers = np.load(
        DATA_DIR / "mineral_endmembers.npy"
    )
    valid_mask = np.load(
        DATA_DIR / "common_valid_wavelength_mask.npy"
    )

    if spectrum.shape != wavelengths.shape:
        raise ValueError("Spectrum and wavelength shapes differ.")

    if endmembers.shape != (
        len(spectrum),
        len(MINERAL_NAMES),
    ):
        raise ValueError("Unexpected endmember dimensions.")

    if valid_mask.shape != spectrum.shape:
        raise ValueError("Validity mask shape differs.")

    relative_uncertainty = load_relative_uncertainty(
        wavelengths
    )

    # Exploratory fractional perturbation scale on I/F.
    perturbation_scale = (
        np.abs(spectrum) * relative_uncertainty
    )

    rng = np.random.default_rng(RANDOM_SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trial_rows = []
    summary_rows = []

    for range_name, lower, upper in WAVELENGTH_RANGES:

        print("\n" + "-" * 60)
        print("WAVELENGTH RANGE:", range_name, "um")

        range_mask = (
            (wavelengths >= lower)
            & (wavelengths <= upper)
        )

        fitting_mask = valid_mask & range_mask

        if not np.any(fitting_mask):
            raise ValueError("No valid channels in this range.")

        observed = spectrum[fitting_mask]
        baseline_coefficients, baseline_reconstruction = (
            estimate_abundances(
                spectrum,
                endmembers,
                fitting_mask,
            )
        )

        baseline_fitted = baseline_reconstruction[fitting_mask]
        baseline_rmse = calculate_rmse(
            observed,
            baseline_fitted,
        )

        print("Usable channels:", len(observed))
        print("Baseline RMSE:", baseline_rmse)

        print("Baseline coefficients:")
        for name, value in zip(
            MINERAL_NAMES, baseline_coefficients
        ):
            print(f"  {name}: {value:.10f}")

        coefficient_runs = []
        reconstruction_runs = []
        trial_rmse_perturbed = []
        trial_rmse_original = []

        for repeat in range(REPEATS):

            # Gaussian and independent-channel assumptions are
            # exploratory, not documented instrument properties.
            noise = rng.normal(
                loc=0.0,
                scale=perturbation_scale,
            )

            perturbed_spectrum = spectrum + noise

            coefficients, reconstruction = estimate_abundances(
                perturbed_spectrum,
                endmembers,
                fitting_mask,
            )

            fitted = reconstruction[fitting_mask]
            perturbed_observed = perturbed_spectrum[fitting_mask]

            rmse_perturbed = calculate_rmse(
                perturbed_observed,
                fitted,
            )

            rmse_original = calculate_rmse(
                observed,
                fitted,
            )

            reconstruction_change = calculate_rmse(
                baseline_fitted,
                fitted,
            )

            coefficient_runs.append(coefficients)
            reconstruction_runs.append(fitted)
            trial_rmse_perturbed.append(rmse_perturbed)
            trial_rmse_original.append(rmse_original)

            trial_rows.append([
                range_name,
                repeat + 1,
                *coefficients.tolist(),
                float(np.sum(coefficients)),
                rmse_perturbed,
                rmse_original,
                reconstruction_change,
            ])

        coefficient_runs = np.asarray(coefficient_runs)
        reconstruction_runs = np.asarray(reconstruction_runs)

        reconstruction_spread = np.sqrt(
            np.mean(
                np.var(reconstruction_runs, axis=0)
            )
        )

        reconstruction_changes = np.sqrt(
            np.mean(
                (
                    reconstruction_runs - baseline_fitted
                ) ** 2,
                axis=1,
            )
        )

        for index, mineral in enumerate(MINERAL_NAMES):

            values = coefficient_runs[:, index]

            summary_rows.append([
                range_name,
                len(observed),
                REPEATS,
                mineral,
                baseline_coefficients[index],
                np.mean(values),
                np.std(values, ddof=1),
                np.median(values),
                np.percentile(values, 2.5),
                np.percentile(values, 97.5),
                np.min(values),
                np.max(values),
                np.mean(values <= 1e-12),
                baseline_rmse,
                np.mean(trial_rmse_perturbed),
                np.mean(trial_rmse_original),
                np.mean(reconstruction_changes),
                reconstruction_spread,
            ])

            print(
                f"{mineral}: mean={np.mean(values):.8f}, "
                f"std={np.std(values, ddof=1):.8f}, "
                f"zero fraction={np.mean(values <= 1e-12):.3f}"
            )

        print(
            "Mean reconstruction change RMSE:",
            np.mean(reconstruction_changes),
        )
        print(
            "Reconstruction spread RMS:",
            reconstruction_spread,
        )

    trial_file = (
        RESULTS_DIR
        / "actual_bennu_exploratory_if_perturbation_trials.csv"
    )

    summary_file = (
        RESULTS_DIR
        / "actual_bennu_exploratory_if_perturbation_summary.csv"
    )

    with open(trial_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "wavelength_range_um",
            "repeat",
            *MINERAL_NAMES,
            "coefficient_sum",
            "rmse_vs_perturbed_spectrum",
            "rmse_vs_original_spectrum",
            "reconstruction_change_rmse",
        ])
        writer.writerows(trial_rows)

    with open(summary_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "wavelength_range_um",
            "usable_channels",
            "repeats",
            "mineral",
            "baseline_coefficient",
            "mean_coefficient",
            "coefficient_std",
            "median_coefficient",
            "perturbation_q2_5",
            "perturbation_q97_5",
            "minimum_coefficient",
            "maximum_coefficient",
            "fraction_zero",
            "baseline_rmse",
            "mean_rmse_vs_perturbed_spectrum",
            "mean_rmse_vs_original_spectrum",
            "mean_reconstruction_change_rmse",
            "reconstruction_spread_rms",
        ])
        writer.writerows(summary_rows)

    print("\nSaved:")
    print(trial_file)
    print(summary_file)

    print("\nExploratory I/F perturbation experiment completed.")
    print(
        "Reminder: empirical perturbation quantiles are NOT "
        "calibrated confidence intervals."
    )


if __name__ == "__main__":
    main()
