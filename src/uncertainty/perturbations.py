
import numpy as np


def add_random_noise(spectrum, sigma, rng=None):
    """
    Add controlled Gaussian noise to a spectrum.

    Parameters
    ----------
    spectrum : array-like
        Original spectral measurements.

    sigma : float or array-like
        Standard deviation of the noise.
        Can be one value or one value per wavelength channel.

    rng : numpy.random.Generator, optional
        Random number generator for reproducible experiments.

    Returns
    -------
    numpy.ndarray
        A new spectrum with Gaussian noise added.
    """

    spectrum = np.asarray(spectrum, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    if spectrum.ndim != 1:
        raise ValueError("Spectrum must be a 1D array.")

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum must contain only finite values.")

    if not np.all(np.isfinite(sigma)):
        raise ValueError("Noise standard deviation must be finite.")

    if np.any(sigma < 0):
        raise ValueError("Noise standard deviation cannot be negative.")

    if sigma.ndim > 1:
        raise ValueError("Sigma must be a scalar or 1D array.")

    if sigma.ndim == 1 and sigma.shape != spectrum.shape:
        raise ValueError("Sigma must have one value per spectrum channel.")

    if rng is None:
        rng = np.random.default_rng()

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=spectrum.shape
    )

    return spectrum + noise
