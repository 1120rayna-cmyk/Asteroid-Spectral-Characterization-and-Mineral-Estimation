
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

LOWER_WAVELENGTH = 1.8
UPPER_WAVELENGTH = 3.7

def main():
    print("=" * 65)
    print("BENNU NNLS ESTIMATION: 1.8–3.7 MICROMETERS")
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
        raise ValueError("Unexpected endmember shape.")

    if valid_mask.shape != spectrum.shape:
        raise ValueError("Validity mask shape does not match.")

    # Restrict fitting to 1.8–3.7 micrometers.
    range_mask = (
        (wavelengths >= LOWER_WAVELENGTH)
        & (wavelengths <= UPPER_WAVELENGTH)
    )

    restricted_mask = valid_mask & range_mask

    if not np.any(restricted_mask):
        raise ValueError("No valid channels in selected wavelength range.")

    # Run NNLS using only the selected wavelength channels.
    coefficients, reconstructed = estimate_abundances(
        spectrum,
        endmembers,
        restricted_mask
    )

    usable = (
        restricted_mask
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

    print("\nWavelength range:", LOWER_WAVELENGTH, "-", UPPER_WAVELENGTH, "um")
    print("Usable channels:", len(observed))

    print("\nNNLS coefficients:")
    for mineral, coefficient in zip(MINERAL_NAMES, coefficients):
        print(f"{mineral}: {coefficient:.10f}")

    print("\nCoefficient sum:", float(np.sum(coefficients)))

    print("\nReconstruction metrics:")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("Mean residual:", mean_residual)
    print("Residual standard deviation:", residual_std)
    print("Maximum absolute residual:", max_absolute_residual)
    print("R-squared:", r_squared)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    prefix = "actual_bennu_1_8_3_7"

    # Save coefficients.
    with open(
        RESULTS_DIR / f"{prefix}_coefficients.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["mineral", "estimated_coefficient"])
        for mineral, coefficient in zip(MINERAL_NAMES, coefficients):
            writer.writerow([mineral, coefficient])

    # Save full-length reconstruction; excluded channels remain NaN.
    np.save(
        RESULTS_DIR / f"{prefix}_reconstruction.npy",
        reconstructed
    )

    full_residuals = np.full(spectrum.shape, np.nan)
    full_residuals[usable] = residuals

    np.save(
        RESULTS_DIR / f"{prefix}_residuals.npy",
        full_residuals
    )

    # Save metrics.
    metrics = [
        ["metric", "value"],
        ["lower_wavelength_um", LOWER_WAVELENGTH],
        ["upper_wavelength_um", UPPER_WAVELENGTH],
        ["usable_channels", len(observed)],
        ["rmse", rmse],
        ["mae", mae],
        ["mean_residual", mean_residual],
        ["residual_std", residual_std],
        ["maximum_absolute_residual", max_absolute_residual],
        ["r_squared", r_squared],
        ["coefficient_sum", float(np.sum(coefficients))],
    ]

    with open(
        RESULTS_DIR / f"{prefix}_metrics.csv",
        "w",
        newline=""
    ) as file:
        csv.writer(file).writerows(metrics)

    # Save channel-wise observed, reconstructed and residual values.
    with open(
        RESULTS_DIR / f"{prefix}_spectral_results.csv",
        "w",
        newline=""
    ) as file:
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

    print("\nSaved restricted-range results:")
    for suffix in [
        "coefficients.csv",
        "reconstruction.npy",
        "residuals.npy",
        "metrics.csv",
        "spectral_results.csv",
    ]:
        print(RESULTS_DIR / f"{prefix}_{suffix}")

    print("\nRestricted-range NNLS estimation completed.")


if __name__ == "__main__":
    main()
