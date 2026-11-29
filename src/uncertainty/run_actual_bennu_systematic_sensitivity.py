
import csv
from pathlib import Path

import numpy as np

from src.uncertainty.estimation_experiment import (
    run_estimation_experiment,
)
from src.mineral_estimation.nnls_unmixing import MINERAL_NAMES


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "uncertainty"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(observed, reconstructed, mask):
    usable = mask & np.isfinite(observed) & np.isfinite(reconstructed)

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

    return rmse, mae, r_squared


def main():
    spectrum = np.load(DATA_DIR / "common_bennu_spectrum.npy")
    wavelengths = np.load(DATA_DIR / "common_wavelengths.npy")
    endmembers = np.load(DATA_DIR / "mineral_endmembers.npy")
    valid_mask = np.load(DATA_DIR / "common_valid_wavelength_mask.npy")

    baseline = run_estimation_experiment(
        wavelengths, spectrum, endmembers, valid_mask
    )

    baseline_coefficients = baseline[0]
    baseline_reconstruction = baseline[1]

    baseline_rmse, _, _ = calculate_metrics(
        baseline[2], baseline[1], baseline[3]
    )

    offsets = [
        -5 * baseline_rmse,
        -baseline_rmse,
        -0.5 * baseline_rmse,
        0.5 * baseline_rmse,
        baseline_rmse,
        5 * baseline_rmse,
    ]

    scaling_factors = [0.95, 0.99, 1.01, 1.05]

    scenarios = []

    for offset in offsets:
        scenarios.append(("offset", offset, {"offset": offset}))

    for factor in scaling_factors:
        scenarios.append(
            ("scaling", factor, {"scaling_factor": factor})
        )

    output_path = (
        RESULTS_DIR / "actual_bennu_systematic_sensitivity.csv"
    )

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "perturbation",
            "parameter_value",
            "calcite",
            "magnetite",
            "olivine",
            "serpentine",
            "calcite_change",
            "magnetite_change",
            "olivine_change",
            "serpentine_change",
            "coefficient_sum",
            "reconstruction_rmse",
            "reconstruction_mae",
            "reconstruction_r_squared",
            "reconstruction_change_rmse",
            "olivine_positive",
        ])

        print("BASELINE")
        print("Coefficients:", baseline_coefficients)
        print("RMSE:", baseline_rmse)

        for name, value, kwargs in scenarios:
            result = run_estimation_experiment(
                wavelengths,
                spectrum,
                endmembers,
                valid_mask,
                **kwargs,
            )

            coefficients = result[0]
            reconstructed = result[1]
            modified_spectrum = result[2]
            modified_mask = result[3]

            rmse, mae, r_squared = calculate_metrics(
                modified_spectrum,
                reconstructed,
                modified_mask,
            )

            changes = coefficients - baseline_coefficients

            # Compare the new reconstruction with the baseline.
            reconstruction_change_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            reconstructed[valid_mask]
                            - baseline_reconstruction[valid_mask]
                        ) ** 2
                    )
                )
            )

            writer.writerow([
                name,
                value,
                *coefficients,
                *changes,
                float(np.sum(coefficients)),
                rmse,
                mae,
                r_squared,
                reconstruction_change_rmse,
                bool(coefficients[2] > 1e-10),
            ])

            print(
                f"{name} = {value:.10f} | "
                f"coefficients = {coefficients} | "
                f"RMSE = {rmse:.8f} | "
                f"reconstruction change = {reconstruction_change_rmse:.8f} | "
                f"olivine positive = {coefficients[2] > 1e-10}"
            )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
