
"""
SYNTHETIC NNLS VALIDATION EXPERIMENTS

These experiments use artificially generated spectra.
They are NOT actual Bennu mineral abundance estimates.
"""

import csv
import numpy as np
from pathlib import Path

from src.mineral_estimation.nnls_unmixing import estimate_abundances


# Reproducibility
rng = np.random.default_rng(42)

N_CHANNELS = 619

MINERAL_NAMES = [
    "calcite",
    "magnetite",
    "olivine",
    "serpentine"
]

TRUE_ABUNDANCES = np.array([0.20, 0.30, 0.10, 0.40])


def calculate_metrics(true_abundances, estimated_abundances,
                      observed, reconstructed, valid_mask):

    coefficient_errors = estimated_abundances - true_abundances

    reconstruction_rmse = np.sqrt(
        np.mean(
            (observed[valid_mask] - reconstructed[valid_mask]) ** 2
        )
    )

    coefficient_mae = np.mean(np.abs(coefficient_errors))

    coefficient_rmse = np.sqrt(
        np.mean(coefficient_errors ** 2)
    )

    maximum_error = np.max(np.abs(coefficient_errors))

    return {
        "reconstruction_rmse": reconstruction_rmse,
        "coefficient_mae": coefficient_mae,
        "coefficient_rmse": coefficient_rmse,
        "maximum_coefficient_error": maximum_error,
        "estimated_coefficient_sum": np.sum(estimated_abundances)
    }


def run_experiment(name, endmembers, spectrum, valid_mask,
                   true_abundances, condition_number=np.nan,
                   noise_level=0.0, endmember_correlation=np.nan):

    estimated, reconstructed = estimate_abundances(
        spectrum,
        endmembers,
        valid_mask
    )

    metrics = calculate_metrics(
        true_abundances,
        estimated,
        spectrum,
        reconstructed,
        valid_mask
    )

    result = {
        "experiment": name,
        "valid_channel_fraction": np.mean(valid_mask),
        "noise_level": noise_level,
        "condition_number": condition_number,
        "endmember_correlation": endmember_correlation,
        **metrics
    }

    print(f"\n{'=' * 55}")
    print(f"SYNTHETIC EXPERIMENT: {name}")
    print(f"{'=' * 55}")

    for mineral, true_value, estimated_value in zip(
        MINERAL_NAMES, true_abundances, estimated
    ):
        print(
            f"{mineral}: True = {true_value:.4f}, "
            f"Estimated = {estimated_value:.4f}"
        )

    print(f"Reconstruction RMSE: {metrics['reconstruction_rmse']:.8f}")
    print(f"Coefficient MAE: {metrics['coefficient_mae']:.8f}")
    print(f"Coefficient RMSE: {metrics['coefficient_rmse']:.8f}")
    print(f"Maximum coefficient error: {metrics['maximum_coefficient_error']:.8f}")
    print(f"Sum of estimated coefficients: {metrics['estimated_coefficient_sum']:.6f}")

    return result


# --------------------------------------------------
# Generate synthetic endmember spectra
# --------------------------------------------------

endmembers = rng.uniform(
    0.1, 1.0,
    size=(N_CHANNELS, 4)
)

true_spectrum = endmembers @ TRUE_ABUNDANCES

full_mask = np.ones(N_CHANNELS, dtype=bool)

results = []


# --------------------------------------------------
# EXPERIMENT 1: Ideal known-mixture recovery
# --------------------------------------------------

results.append(
    run_experiment(
        "Ideal known-mixture recovery",
        endmembers,
        true_spectrum,
        full_mask,
        TRUE_ABUNDANCES
    )
)


# --------------------------------------------------
# EXPERIMENT 2: Noise sensitivity
# --------------------------------------------------

noise_level = 0.02 * np.std(true_spectrum)

noise = rng.normal(
    0,
    noise_level,
    size=N_CHANNELS
)

noisy_spectrum = true_spectrum + noise

results.append(
    run_experiment(
        "Noise sensitivity",
        endmembers,
        noisy_spectrum,
        full_mask,
        TRUE_ABUNDANCES,
        noise_level=noise_level
    )
)


# --------------------------------------------------
# EXPERIMENT 3: Highly correlated endmembers
# --------------------------------------------------

correlated_endmembers = endmembers.copy()

correlated_endmembers[:, 1] = (
    correlated_endmembers[:, 0]
    + rng.normal(0, 0.002, size=N_CHANNELS)
)

correlated_spectrum = (
    correlated_endmembers @ TRUE_ABUNDANCES
)

condition_number = np.linalg.cond(correlated_endmembers)

endmember_correlation = np.corrcoef(
    correlated_endmembers[:, 0],
    correlated_endmembers[:, 1]
)[0, 1]

results.append(
    run_experiment(
        "Highly correlated endmembers (no noise)",
        correlated_endmembers,
        correlated_spectrum,
        full_mask,
        TRUE_ABUNDANCES,
        condition_number=condition_number,
        endmember_correlation=endmember_correlation
    )
)


# --------------------------------------------------
# EXPERIMENT 4: Correlated endmembers with noise
# --------------------------------------------------

correlated_noise_level = (
    0.02 * np.std(correlated_spectrum)
)

correlated_noise = rng.normal(
    0,
    correlated_noise_level,
    size=N_CHANNELS
)

noisy_correlated_spectrum = (
    correlated_spectrum + correlated_noise
)

results.append(
    run_experiment(
        "Correlated endmembers with noise",
        correlated_endmembers,
        noisy_correlated_spectrum,
        full_mask,
        TRUE_ABUNDANCES,
        condition_number=condition_number,
        noise_level=correlated_noise_level,
        endmember_correlation=endmember_correlation
    )
)


# --------------------------------------------------
# EXPERIMENT 5: Missing wavelength channels
# --------------------------------------------------

missing_mask = np.ones(N_CHANNELS, dtype=bool)

missing_indices = rng.choice(
    N_CHANNELS,
    size=int(0.25 * N_CHANNELS),
    replace=False
)

missing_mask[missing_indices] = False

results.append(
    run_experiment(
        "25 percent missing wavelength channels",
        endmembers,
        true_spectrum,
        missing_mask,
        TRUE_ABUNDANCES
    )
)


# --------------------------------------------------
# EXPERIMENT 6: Coefficients do not have to sum to one
# --------------------------------------------------

unnormalized_true_abundances = np.array([
    0.40, 0.50, 0.30, 0.30
])

unnormalized_spectrum = (
    endmembers @ unnormalized_true_abundances
)

results.append(
    run_experiment(
        "Unnormalized coefficient demonstration",
        endmembers,
        unnormalized_spectrum,
        full_mask,
        unnormalized_true_abundances
    )
)


# --------------------------------------------------
# Save synthetic experiment results
# --------------------------------------------------

output_directory = Path("results/mineral_estimation")
output_directory.mkdir(parents=True, exist_ok=True)

output_file = output_directory / "synthetic_validation_results.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print("\n" + "=" * 55)
print("SYNTHETIC VALIDATION COMPLETED")
print("=" * 55)
print(f"Results saved to: {output_file}")
print("IMPORTANT: All results are synthetic, not Bennu estimates.")

