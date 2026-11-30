
import numpy as np

from src.uncertainty.perturbations import add_random_noise
from src.uncertainty.systematic_perturbations import (
    apply_additive_offset,
    apply_multiplicative_scaling
)
from src.uncertainty.missing_bands import apply_missing_band


def run_experiment(
    wavelengths,
    spectrum,
    valid_mask,
    noise_sigma=None,
    offset=None,
    scaling_factor=None,
    missing_bands=None,
    rng=None
):
    """
    Apply selected perturbations to a spectral dataset.

    All perturbations are optional.

    Parameters
    ----------
    wavelengths : array-like
        Wavelength values in micrometers.

    spectrum : array-like
        Original spectral measurements.

    valid_mask : array-like
        Boolean mask of valid wavelength channels.

    noise_sigma : float or array-like, optional
        Standard deviation for Gaussian noise.

    offset : float, optional
        Constant additive offset.

    scaling_factor : float, optional
        Positive multiplicative scaling factor.

    missing_bands : list of tuples, optional
        Wavelength intervals to exclude, e.g. [(2.6, 2.8)].

    rng : numpy.random.Generator, optional
        Random generator for reproducible noise.

    Returns
    -------
    tuple
        Modified spectrum and modified Boolean mask.
    """

    wavelengths = np.asarray(wavelengths, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    valid_mask = np.asarray(valid_mask)

    if wavelengths.ndim != 1 or spectrum.ndim != 1:
        raise ValueError("Wavelengths and spectrum must be 1D arrays.")

    if valid_mask.ndim != 1:
        raise ValueError("Valid mask must be a 1D array.")

    if wavelengths.shape != spectrum.shape:
        raise ValueError("Wavelengths and spectrum must have matching shapes.")

    if wavelengths.shape != valid_mask.shape:
        raise ValueError("Wavelengths and mask must have matching shapes.")

    if valid_mask.dtype != np.bool_:
        raise ValueError("Valid mask must contain Boolean values.")

    if not np.all(np.isfinite(wavelengths)):
        raise ValueError("Wavelengths must contain only finite values.")

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum must contain only finite values.")

    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError("Wavelengths must be strictly increasing.")

    modified_spectrum = spectrum.copy()
    modified_mask = valid_mask.copy()

    # Apply random noise if requested.
    if noise_sigma is not None:
        modified_spectrum = add_random_noise(
            modified_spectrum, noise_sigma, rng
        )

    # Apply additive offset if requested.
    if offset is not None:
        modified_spectrum = apply_additive_offset(
            modified_spectrum, offset
        )

    # Apply multiplicative scaling if requested.
    if scaling_factor is not None:
        modified_spectrum = apply_multiplicative_scaling(
            modified_spectrum, scaling_factor
        )

    # Apply missing wavelength intervals if requested.
    if missing_bands is not None:
        for lower, upper in missing_bands:
            modified_mask = apply_missing_band(
                wavelengths, modified_mask, lower, upper
            )

    return modified_spectrum, modified_mask
