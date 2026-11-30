
import csv
from pathlib import Path

import numpy as np

from src.uncertainty.estimation_experiment import (
    run_estimation_experiment,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "uncertainty"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(observed, reconstructed, mask):
    usable = (
        mask
        & np.isfinite(observed)
        & np.isfinite(reconstructed)
    )

    actual = observed[usable]
    fitted = reconstructed[usable]

    residuals = actual - fitted

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))

    r_squared = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 0 else float("nan")
    )

    return len(actual), rmse, mae, r_squared


def main():
    spectrum = np.load(DATA_DIR / "common_bennu_spectrum.npy")
    wavelengths = np.load(DATA_DIR / "common_wavelengths.npy")
    endmembers = np.load(DATA_DIR / "mineral_endmembers.npy")
    valid_mask = np.load(
        DATA_DIR / "common_valid_wavelength_mask.npy"
    )

    # Original baseline.
    baseline = run_estimation_experiment(
        wavelengths,
        spectrum,
        endmembers,
        valid_mask,
    )

    baseline_coefficients = baseline[0]
    baseline_reconstruction = baseline[1]

    scenarios = [
        ("hydration_region", [(2.60, 3.20)]),
        ("serpentine_splice_region", [(3.10, 3.30)]),
        ("long_wavelength_region", [(3.70, 3.995)]),
        (
            "all_three_regions",
            [(2.60, 3.20), (3.10, 3.30), (3.70, 3.995)],
        ),
    ]

    output_path = (
        RESULTS_DIR / "actual_bennu_missing_band_sensitivity.csv"
    )

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "scenario",
            "excluded_intervals_um",
            "usable_channels",
            "calcite",
            "magnetite",
            "olivine",
            "serpentine",
            "calcite_change",
            "magnetite_change",
            "olivine_change",
            "serpentine_change",
            "baseline_rmse_same_channels",
            "perturbed_rmse",
            "perturbed_mae",
            "perturbed_r_squared",
            "reconstruction_change_rmse",
        ])

        print("BASELINE COEFFICIENTS:")
        print(baseline_coefficients)

        for name, intervals in scenarios:
            result = run_estimation_experiment(
                wavelengths,
                spectrum,
                endmembers,
                valid_mask,
                missing_bands=intervals,
            )

            coefficients = result[0]
            reconstructed = result[1]
            modified_spectrum = result[2]
            modified_mask = result[3]

            # Compare both reconstructions on identical retained channels.
            usable_count, perturbed_rmse, mae, r_squared = (
                calculate_metrics(
                    modified_spectrum,
                    reconstructed,
                    modified_mask,
                )
            )

            _, baseline_same_rmse, _, _ = calculate_metrics(
                spectrum,
                baseline_reconstruction,
                modified_mask,
            )

            common = (
                modified_mask
                & np.isfinite(reconstructed)
                & np.isfinite(baseline_reconstruction)
            )

            reconstruction_change_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            reconstructed[common]
                            - baseline_reconstruction[common]
                        ) ** 2
                    )
                )
            )

            changes = coefficients - baseline_coefficients

            writer.writerow([
                name,
                str(intervals),
                usable_count,
                *coefficients,
                *changes,
                baseline_same_rmse,
                perturbed_rmse,
                mae,
                r_squared,
                reconstruction_change_rmse,
            ])

            print(f"\n{name}")
            print("Excluded intervals:", intervals)
            print("Usable channels:", usable_count)
            print("Coefficients:", coefficients)
            print("Coefficient changes:", changes)
            print("Baseline RMSE on same channels:", baseline_same_rmse)
            print("Perturbed RMSE:", perturbed_rmse)
            print("Reconstruction change RMSE:", reconstruction_change_rmse)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
