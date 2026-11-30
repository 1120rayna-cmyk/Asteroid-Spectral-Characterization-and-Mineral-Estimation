
import numpy as np


def apply_missing_band(wavelengths, valid_mask, lower_bound, upper_bound):
    """
    Mark a wavelength interval as unavailable for analysis.

    Parameters
    ----------
    wavelengths : array-like
        Wavelength values in micrometers.

    valid_mask : array-like
        Boolean mask indicating currently valid channels.

    lower_bound : float
        Lower wavelength boundary of the missing interval.

    upper_bound : float
        Upper wavelength boundary of the missing interval.

    Returns
    -------
    numpy.ndarray
        A new Boolean mask with the selected interval marked False.
    """

    wavelengths = np.asarray(wavelengths, dtype=float)
    valid_mask = np.asarray(valid_mask)

    if wavelengths.ndim != 1:
        raise ValueError("Wavelengths must be a 1D array.")

    if valid_mask.ndim != 1:
        raise ValueError("Valid mask must be a 1D array.")

    if wavelengths.shape != valid_mask.shape:
        raise ValueError("Wavelengths and valid mask must have matching shapes.")

    if valid_mask.dtype != np.bool_:
        raise ValueError("Valid mask must contain Boolean values.")

    if not np.all(np.isfinite(wavelengths)):
        raise ValueError("Wavelengths must contain only finite values.")

    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
        raise ValueError("Band boundaries must be finite.")

    if lower_bound >= upper_bound:
        raise ValueError("Lower boundary must be smaller than upper boundary.")

    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError("Wavelengths must be strictly increasing.")

    # Create a copy so the original mask is not modified.
    modified_mask = valid_mask.copy()

    # Mark channels within the selected interval as unavailable.
    missing_channels = (
        (wavelengths >= lower_bound) &
        (wavelengths <= upper_bound)
    )

    modified_mask[missing_channels] = False

    return modified_mask
