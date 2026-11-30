
from src.uncertainty.experiment_runner import run_experiment
from src.mineral_estimation.nnls_unmixing import estimate_abundances


def run_estimation_experiment(
    wavelengths,
    spectrum,
    endmembers,
    valid_mask,
    noise_sigma=None,
    offset=None,
    scaling_factor=None,
    missing_bands=None,
    rng=None
):
    """
    Apply spectral perturbations and estimate mineral contributions.

    Returns:
        abundances: Estimated non-negative mineral coefficients.
        reconstructed_spectrum: Spectrum reconstructed by NNLS.
        modified_spectrum: Perturbed input spectrum.
        modified_mask: Updated validity mask.
    """

    modified_spectrum, modified_mask = run_experiment(
        wavelengths=wavelengths,
        spectrum=spectrum,
        valid_mask=valid_mask,
        noise_sigma=noise_sigma,
        offset=offset,
        scaling_factor=scaling_factor,
        missing_bands=missing_bands,
        rng=rng
    )

    abundances, reconstructed_spectrum = estimate_abundances(
        modified_spectrum,
        endmembers,
        modified_mask
    )

    return (
        abundances,
        reconstructed_spectrum,
        modified_spectrum,
        modified_mask
    )
