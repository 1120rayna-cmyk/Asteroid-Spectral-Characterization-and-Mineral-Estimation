
import csv
from pathlib import Path

import numpy as np

from src.mineral_estimation.nnls_unmixing import (
    estimate_abundances,
    MINERAL_NAMES,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "mineral_estimation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(observed, reconstructed):
    residuals = observed - reconstructed

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    mean_residual = float(np.mean(residuals))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))

    r_squared = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 0
        else float("nan")
    )

    return rmse, mae, mean_residual, r_squared


def main():
    print("=" * 65)
    print("BENNU NNLS: NORMALIZED VS UNNORMALIZED ENDMEMBER COMPARISON")
    print("=" * 65)

    spectrum = np.load(DATA_DIR / "common_bennu_spectrum.npy")
    wavelengths = np.load(DATA_DIR / "common_wavelengths.npy")
    endmembers = np.load(DATA_DIR / "mineral_endmembers.npy")
    valid_mask = np.load(
        DATA_DIR / "common_valid_wavelength_mask.npy"
    )

    if spectrum.shape != wavelengths.shape:
        raise ValueError("Spectrum and wavelength shapes do not match.")

    if endmembers.shape != (len(spectrum), len(MINERAL_NAMES)):
        raise ValueError("Unexpected endmember matrix shape.")

    ranges = [
        (1.8, 4.0),
        (1.8, 3.7),
    ]

    output_rows = []
    reconstruction_files = []

    for lower, upper in ranges:
        mask = (
            valid_mask
            & np.isfinite(spectrum)
            & (wavelengths >= lower)
            & (wavelengths <= upper)
            & np.all(np.isfinite(endmembers), axis=1)
        )

        if not np.any(mask):
            raise ValueError(
                f"No usable channels in {lower}-{upper} um."
            )

        observed = spectrum[mask]
        selected_endmembers = endmembers[mask, :]

        # Calculate L2 norm of each endmember over this wavelength range.
        column_norms = np.linalg.norm(
            selected_endmembers,
            axis=0
        )

        if np.any(column_norms == 0):
            raise ValueError("An endmember has zero L2 norm.")

        # Normalize each mineral endmember column.
        normalized_endmembers = endmembers / column_norms

        # Fit using original endmembers.
        raw_coefficients, raw_reconstruction = estimate_abundances(
            spectrum,
            endmembers,
            mask
        )

        # Fit using L2-normalized endmembers.
        normalized_coefficients, normalized_reconstruction = (
            estimate_abundances(
                spectrum,
                normalized_endmembers,
                mask
            )
        )

        raw_fitted = raw_reconstruction[mask]
        normalized_fitted = normalized_reconstruction[mask]

        raw_metrics = calculate_metrics(observed, raw_fitted)

        normalized_metrics = calculate_metrics(
            observed,
            normalized_fitted
        )

        max_reconstruction_difference = float(
            np.max(np.abs(raw_fitted - normalized_fitted))
        )

        print(f"\nWavelength range: {lower}-{upper} um")
        print("Usable channels:", int(np.sum(mask)))

        print("\nOriginal endmember coefficients:")
        for name, value in zip(MINERAL_NAMES, raw_coefficients):
            print(f"{name}: {value:.10f}")

        print("\nNormalized endmember coefficients:")
        for name, value in zip(
            MINERAL_NAMES,
            normalized_coefficients
        ):
            print(f"{name}: {value:.10f}")

        print("\nEndmember L2 norms:")
        for name, value in zip(MINERAL_NAMES, column_norms):
            print(f"{name}: {value:.10f}")

        print("\nReconstruction comparison:")
        print("Original RMSE:", raw_metrics[0])
        print("Normalized RMSE:", normalized_metrics[0])
        print("Original MAE:", raw_metrics[1])
        print("Normalized MAE:", normalized_metrics[1])
        print("Original R-squared:", raw_metrics[3])
        print("Normalized R-squared:", normalized_metrics[3])
        print(
            "Maximum reconstruction difference:",
            max_reconstruction_difference
        )

        for label, coefficients, metrics in [
            ("unnormalized", raw_coefficients, raw_metrics),
            ("l2_normalized", normalized_coefficients, normalized_metrics),
        ]:
            row = {
                "wavelength_range_um": f"{lower}-{upper}",
                "normalization": label,
                "usable_channels": int(np.sum(mask)),
                "coefficient_sum": float(np.sum(coefficients)),
                "rmse": metrics[0],
                "mae": metrics[1],
                "mean_residual": metrics[2],
                "r_squared": metrics[3],
                "maximum_reconstruction_difference": (
                    max_reconstruction_difference
                ),
            }

            for name, coefficient in zip(
                MINERAL_NAMES,
                coefficients
            ):
                row[f"{name}_coefficient"] = float(coefficient)

            for name, norm in zip(MINERAL_NAMES, column_norms):
                row[f"{name}_original_l2_norm"] = float(norm)

            output_rows.append(row)

        reconstruction_path = (
            RESULTS_DIR
            / f"actual_bennu_{str(lower).replace('.', '_')}_"
              f"{str(upper).replace('.', '_')}_l2_normalized_reconstruction.npy"
        )

        np.save(reconstruction_path, normalized_reconstruction)
        reconstruction_files.append(reconstruction_path)

    # Save comparison table.
    output_path = (
        RESULTS_DIR / "actual_bennu_normalization_comparison.csv"
    )

    fieldnames = list(output_rows[0].keys())

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nSaved comparison results:")
    print(output_path)

    for path in reconstruction_files:
        print(path)

    print("\nNormalization comparison completed.")


if __name__ == "__main__":
    main()
