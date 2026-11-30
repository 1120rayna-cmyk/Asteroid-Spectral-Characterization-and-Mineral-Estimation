
import numpy as np

from src.uncertainty.estimation_experiment import run_estimation_experiment
from src.mineral_estimation.nnls_unmixing import MINERAL_NAMES


# All spectra and perturbations in this script are synthetic.
RANDOM_SEED = 42
REPETITIONS = 100

TRUE_COEFFICIENTS = np.array([0.2, 0.3, 0.1, 0.4])

NOISE_LEVELS = [0.001, 0.005, 0.01]
OFFSETS = [-0.005, 0.005]
SCALING_FACTORS = [0.95, 1.05]

MISSING_INTERVALS = [
    (2.2, 2.5),
    (2.8, 3.1),
    (1.95, 2.75),
    (2.85, 3.25),
]


def create_synthetic_data(correlated=False):
    wavelengths = np.linspace(1.8, 4.0, 100)

    centers = [2.05, 2.55, 3.05, 3.55]
    widths = [0.13, 0.16, 0.14, 0.17]

    if not correlated:
        endmembers = np.column_stack([
            0.05 + 0.7 * np.exp(
                -0.5 * ((wavelengths - center) / width) ** 2
            )
            for center, width in zip(centers, widths)
        ])
    else:
        # Shared spectral shape with weaker individual features.
        common_shape = (
            0.05
            + 0.7 * np.exp(
                -0.5 * ((wavelengths - 2.9) / 0.8) ** 2
            )
        )

        endmembers = np.column_stack([
            common_shape
            + 0.15 * np.exp(
                -0.5 * ((wavelengths - center) / width) ** 2
            )
            for center, width in zip(centers, widths)
        ])

    spectrum = endmembers @ TRUE_COEFFICIENTS
    valid_mask = np.ones(len(wavelengths), dtype=bool)

    return wavelengths, spectrum, endmembers, valid_mask


def run_trial(
    wavelengths,
    spectrum,
    endmembers,
    valid_mask,
    reference_coefficients,
    rng,
    **perturbations
):
    coefficients, reconstructed, modified, modified_mask = (
        run_estimation_experiment(
            wavelengths=wavelengths,
            spectrum=spectrum,
            endmembers=endmembers,
            valid_mask=valid_mask,
            rng=rng,
            **perturbations
        )
    )

    usable = (
        modified_mask
        & np.isfinite(modified)
        & np.isfinite(reconstructed)
    )

    if not np.any(usable):
        raise ValueError("No usable channels remain.")

    reconstruction_rmse = np.sqrt(
        np.mean(
            (modified[usable] - reconstructed[usable]) ** 2
        )
    )

    coefficient_rmse = np.sqrt(
        np.mean(
            (coefficients - reference_coefficients) ** 2
        )
    )

    return (
        coefficients,
        reconstruction_rmse,
        coefficient_rmse,
        np.count_nonzero(usable),
    )


def run_scenario(
    name,
    wavelengths,
    spectrum,
    endmembers,
    valid_mask,
    reference_coefficients=None,
    repetitions=1,
    **perturbations
):
    if reference_coefficients is None:
        reference_coefficients = TRUE_COEFFICIENTS

    rng = np.random.default_rng(RANDOM_SEED)

    coefficient_results = []
    reconstruction_errors = []
    coefficient_errors = []
    channel_counts = []

    for _ in range(repetitions):
        (
            coefficients,
            reconstruction_rmse,
            coefficient_rmse,
            usable_channels,
        ) = run_trial(
            wavelengths,
            spectrum,
            endmembers,
            valid_mask,
            reference_coefficients,
            rng,
            **perturbations
        )

        coefficient_results.append(coefficients)
        reconstruction_errors.append(reconstruction_rmse)
        coefficient_errors.append(coefficient_rmse)
        channel_counts.append(usable_channels)

    coefficient_results = np.asarray(coefficient_results)

    mean_coefficients = np.mean(coefficient_results, axis=0)
    std_coefficients = np.std(coefficient_results, axis=0)

    print(f"\n--- {name} ---")
    print(f"Trials: {repetitions}")
    print(
        f"Usable channels: "
        f"{np.mean(channel_counts):.1f}/{len(wavelengths)}"
    )

    for i, mineral in enumerate(MINERAL_NAMES):
        print(
            f"{mineral}: "
            f"mean={mean_coefficients[i]:.5f}, "
            f"std={std_coefficients[i]:.5f}"
        )

    print(
        "Mean reconstruction RMSE: "
        f"{np.mean(reconstruction_errors):.6f}"
    )
    print(
        "Mean coefficient recovery RMSE: "
        f"{np.mean(coefficient_errors):.6f}"
    )


def report_endmember_similarity(endmembers):
    correlation_matrix = np.corrcoef(endmembers.T)

    upper_indices = np.triu_indices(
        len(MINERAL_NAMES),
        k=1
    )

    correlations = np.abs(correlation_matrix[upper_indices])

    print(
        "Maximum absolute pairwise endmember correlation:",
        f"{np.max(correlations):.5f}"
    )

    print(
        "Endmember matrix condition number:",
        f"{np.linalg.cond(endmembers):.5f}"
    )


def main():
    wavelengths, spectrum, endmembers, valid_mask = (
        create_synthetic_data()
    )

    print("===== SYNTHETIC ROBUSTNESS EXPERIMENTS =====")
    print("Random seed:", RANDOM_SEED)
    print("True coefficients:", TRUE_COEFFICIENTS)

    # 1. Baseline
    run_scenario(
        "BASELINE",
        wavelengths,
        spectrum,
        endmembers,
        valid_mask,
    )

    # 2. Random noise
    for sigma in NOISE_LEVELS:
        run_scenario(
            f"RANDOM NOISE sigma={sigma}",
            wavelengths,
            spectrum,
            endmembers,
            valid_mask,
            repetitions=REPETITIONS,
            noise_sigma=sigma,
        )

    # 3. Additive offsets
    for offset in OFFSETS:
        run_scenario(
            f"ADDITIVE OFFSET {offset}",
            wavelengths,
            spectrum,
            endmembers,
            valid_mask,
            offset=offset,
        )

    # 4. Multiplicative scaling
    for factor in SCALING_FACTORS:
        run_scenario(
            f"SCALING FACTOR {factor}",
            wavelengths,
            spectrum,
            endmembers,
            valid_mask,
            reference_coefficients=TRUE_COEFFICIENTS * factor,
            scaling_factor=factor,
        )

    # 5. Missing wavelength intervals
    for interval in MISSING_INTERVALS:
        run_scenario(
            f"MISSING BAND {interval} WITH NOISE",
            wavelengths,
            spectrum,
            endmembers,
            valid_mask,
            repetitions=REPETITIONS,
            noise_sigma=0.005,
            missing_bands=[interval],
        )

    # 6. Combined perturbations
    run_scenario(
        "COMBINED PERTURBATIONS",
        wavelengths,
        spectrum,
        endmembers,
        valid_mask,
        reference_coefficients=TRUE_COEFFICIENTS * 1.05,
        repetitions=REPETITIONS,
        noise_sigma=0.005,
        offset=0.005,
        scaling_factor=1.05,
        missing_bands=[(2.8, 3.1)],
    )

    # 7. Correlated endmembers
    (
        corr_wavelengths,
        corr_spectrum,
        corr_endmembers,
        corr_mask,
    ) = create_synthetic_data(correlated=True)

    print("\n===== CORRELATED ENDMEMBER EXPERIMENT =====")
    report_endmember_similarity(corr_endmembers)

    run_scenario(
        "CORRELATED ENDMEMBERS WITH NOISE",
        corr_wavelengths,
        corr_spectrum,
        corr_endmembers,
        corr_mask,
        repetitions=REPETITIONS,
        noise_sigma=0.005,
    )


if __name__ == "__main__":
    main()
