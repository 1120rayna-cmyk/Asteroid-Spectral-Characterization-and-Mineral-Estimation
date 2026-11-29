
import numpy as np


def apply_additive_offset(spectrum, offset):
    """
    Apply a constant additive offset to a spectrum.

    Parameters
    ----------
    spectrum : array-like
        Original spectral measurements.

    offset : float
        Constant value added to every channel.

    Returns
    -------
    numpy.ndarray
        Spectrum with additive offset applied.
    """

    spectrum = np.asarray(spectrum, dtype=float)

    if spectrum.ndim != 1:
        raise ValueError("Spectrum must be a 1D array.")

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum must contain only finite values.")

    if not np.isfinite(offset):
        raise ValueError("Offset must be finite.")

    return spectrum + offset


def apply_multiplicative_scaling(spectrum, factor):
    """
    Apply a multiplicative scaling factor to a spectrum.

    Parameters
    ----------
    spectrum : array-like
        Original spectral measurements.

    factor : float
        Positive scaling factor. For example, 1.05 represents
        a 5% increase and 0.95 represents a 5% decrease.

    Returns
    -------
    numpy.ndarray
        Spectrum after multiplicative scaling.
    """

    spectrum = np.asarray(spectrum, dtype=float)

    if spectrum.ndim != 1:
        raise ValueError("Spectrum must be a 1D array.")

    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum must contain only finite values.")

    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Scaling factor must be finite and positive.")

    return spectrum * factor
