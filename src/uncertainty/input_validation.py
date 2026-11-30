
import numpy as np


def validate_inputs(
    wavelengths,
    spectrum,
    endmembers,
    valid_mask
):
    """
    Validate and filter spectral inputs before uncertainty analysis.

    Expected shapes:
        wavelengths: (n_channels,)
        spectrum:    (n_channels,)
        endmembers:  (n_channels, n_minerals)
        valid_mask:  (n_channels,)

    Returns:
        filtered_wavelengths
        filtered_spectrum
        filtered_endmembers
        original_valid_indices
    """

    wavelengths = np.asarray(wavelengths, dtype=float)
    spectrum = np.asarray(spectrum, dtype=float)
    endmembers = np.asarray(endmembers, dtype=float)
    valid_mask = np.asarray(valid_mask)

    # Check array dimensions
    if wavelengths.ndim != 1:
        raise ValueError("Wavelengths must be a 1D array.")

    if spectrum.ndim != 1:
        raise ValueError("Spectrum must be a 1D array.")

    if endmembers.ndim != 2:
        raise ValueError("Endmembers must be a 2D array.")

    if valid_mask.ndim != 1:
        raise ValueError("Valid mask must be a 1D array.")

    # Check matching channel counts
    n_channels = len(wavelengths)

    if len(spectrum) != n_channels:
        raise ValueError("Wavelength and spectrum lengths do not match.")

    if endmembers.shape[0] != n_channels:
        raise ValueError("Wavelength and endmember channel counts do not match.")

    if len(valid_mask) != n_channels:
        raise ValueError("Valid mask length does not match the channel count.")

    if valid_mask.dtype != np.bool_:
        raise ValueError("Valid mask must contain Boolean values (True/False).")

    if endmembers.shape[1] == 0:
        raise ValueError("At least one mineral endmember is required.")

    # Identify the channels selected for analysis
    valid_indices = np.flatnonzero(valid_mask)

    if len(valid_indices) == 0:
        raise ValueError("No valid wavelength channels are available.")

    # Check selected data for invalid numerical values
    if not np.all(np.isfinite(wavelengths[valid_indices])):
        raise ValueError("Valid wavelengths contain non-finite values.")

    if not np.all(np.isfinite(spectrum[valid_indices])):
        raise ValueError("Valid spectrum channels contain non-finite values.")

    if not np.all(np.isfinite(endmembers[valid_indices, :])):
        raise ValueError("Valid endmember channels contain non-finite values.")

    # Wavelengths must increase across selected channels
    selected_wavelengths = wavelengths[valid_indices]

    if np.any(np.diff(selected_wavelengths) <= 0):
        raise ValueError("Valid wavelengths must be strictly increasing.")

    # Return only the selected channels
    return (
        selected_wavelengths,
        spectrum[valid_indices],
        endmembers[valid_indices, :],
        valid_indices
    )
