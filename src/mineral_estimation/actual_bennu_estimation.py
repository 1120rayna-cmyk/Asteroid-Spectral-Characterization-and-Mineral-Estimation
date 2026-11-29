
import csv
from pathlib import Path

import numpy as np

from src.mineral_estimation.nnls_unmixing import (
    estimate_abundances,
    MINERAL_NAMES,
)


# Project root
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "mineral_estimation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("ACTUAL BENNU SPECTRUM: NNLS MINERAL ESTIMATION")
    print("=" * 60)

    # 1. Load processed data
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

    # 2. Verify dimensions and mineral ordering
    if spectrum.shape != wavelengths.shape:
        raise ValueError("Spectrum and wavelength shapes do not match.")

    if endmembers.shape != (len(spectrum), len(MINERAL_NAMES)):
        raise ValueError("Unexpected mineral endmember shape.")

    if valid_mask.shape != spectrum.shape:
        raise ValueError("Validity mask shape does not match spectrum.")

    print("\nInput data loaded successfully.")
    print("Wavelength range:", wavelengths.min(), "to", wavelengths.max(), "micrometers")
    print("Total channels:", len(wavelengths))
    print("Mineral order:", MINERAL_NAMES)

    # 3. Report negative observations
    negative_count = int(np.sum(spectrum < 0))

    print("\nBennu spectrum checks:")
    print("Negative observations:", negative_count)
    print("Minimum observed value:", np.min(spectrum))
    print("Maximum observed value:", np.max(spectrum))

    # 4. Run NNLS
    coefficients, reconstructed = estimate_abundances(
        spectrum,
        endmembers,
        valid_mask
    )

    # 5. Calculate residuals on usable channels
    usable = (
        valid_mask
        & np.isfinite(spectrum)
        & np.isfinite(reconstructed)
    )

    observed = spectrum[usable]
    fitted = reconstructed[usable]

    residuals = observed - fitted

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    mean_residual = float(np.mean(residuals))
    residual_std = float(np.std(residuals))
    max_absolute_residual = float(np.max(np.abs(residuals)))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))

    r_squared = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 0
        else float("nan")
    )

    # 6. Print fitted coefficients
    print("\nEstimated NNLS coefficients:")
    for mineral, coefficient in zip(MINERAL_NAMES, coefficients):
        print(f"{mineral}: {coefficient:.10f}")

    print("\nCoefficient checks:")
    print("All coefficients non-negative:", bool(np.all(coefficients >= 0)))
    print("Coefficient sum:", float(np.sum(coefficients)))

    # 7. Print reconstruction metrics
    print("\nReconstruction metrics:")
    print("Usable channels:", len(observed))
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("Mean residual:", mean_residual)
    print("Residual standard deviation:", residual_std)
    print("Maximum absolute residual:", max_absolute_residual)
    print("R-squared:", r_squared)

    # 8. Save estimated coefficients
    coefficient_path = RESULTS_DIR / "actual_bennu_coefficients.csv"

    with open(coefficient_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mineral", "estimated_coefficient"])

        for mineral, coefficient in zip(MINERAL_NAMES, coefficients):
            writer.writerow([mineral, coefficient])

    # 9. Save reconstructed spectrum and residuals
    np.save(
        RESULTS_DIR / "actual_bennu_reconstruction.npy",
        reconstructed
    )

    full_residuals = np.full(spectrum.shape, np.nan)
    full_residuals[usable] = residuals

    np.save(
        RESULTS_DIR / "actual_bennu_residuals.npy",
        full_residuals
    )

    # 10. Save wavelength-wise results
    spectral_path = RESULTS_DIR / "actual_bennu_spectral_results.csv"

    with open(spectral_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "wavelength_um",
            "observed_bennu",
            "reconstructed_bennu",
            "residual",
            "valid_channel",
        ])

        for i in range(len(wavelengths)):
            writer.writerow([
                wavelengths[i],
                spectrum[i],
                reconstructed[i],
                full_residuals[i],
                bool(usable[i]),
            ])

    # 11. Save quantitative metrics
    metrics_path = RESULTS_DIR / "actual_bennu_metrics.csv"

    metrics = [
        ["metric", "value"],
        ["usable_channels", len(observed)],
        ["negative_observations", negative_count],
        ["rmse", rmse],
        ["mae", mae],
        ["mean_residual", mean_residual],
        ["residual_std", residual_std],
        ["maximum_absolute_residual", max_absolute_residual],
        ["r_squared", r_squared],
        ["coefficient_sum", float(np.sum(coefficients))],
    ]

    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(metrics)

    print("\nSaved output files:")
    print(coefficient_path)
    print(RESULTS_DIR / "actual_bennu_reconstruction.npy")
    print(RESULTS_DIR / "actual_bennu_residuals.npy")
    print(spectral_path)
    print(metrics_path)

    print("\nNNLS estimation completed.")


if __name__ == "__main__":
    main()
