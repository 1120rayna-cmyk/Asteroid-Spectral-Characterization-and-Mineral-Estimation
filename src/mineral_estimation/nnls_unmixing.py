
import numpy as np
from scipy.optimize import nnls


MINERAL_NAMES = ["calcite", "magnetite", "olivine", "serpentine"]


def estimate_abundances(spectrum, endmembers, valid_mask=None):
    """
    Estimate non-negative mineral contributions using NNLS.

    Parameters
    ----------
    spectrum : array-like, shape (n_channels,)
        Observed spectrum.
    endmembers : array-like, shape (n_channels, n_minerals)
        Matrix containing mineral reference spectra as columns.
    valid_mask : array-like of bool, shape (n_channels,), optional
        Boolean mask indicating usable wavelength channels.

    Returns
    -------
    abundances : ndarray, shape (n_minerals,)
        Non-negative fitted coefficients.
    reconstructed_spectrum : ndarray, shape (n_channels,)
        Reconstructed spectrum. Excluded channels are NaN.

    Notes
    -----
    The function does not normalize the input spectra.
    Coefficients are fitted contributions, not automatically
    physical mineral abundance percentages.
    """

    spectrum = np.asarray(spectrum, dtype=float)
    endmembers = np.asarray(endmembers, dtype=float)

    # Validate dimensions
    if spectrum.ndim != 1:
        raise ValueError("spectrum must be a 1D array.")

    if endmembers.ndim != 2:
        raise ValueError("endmembers must be a 2D array.")

    if spectrum.shape[0] != endmembers.shape[0]:
        raise ValueError(
            "spectrum and endmembers must have the same number of channels."
        )

    if endmembers.shape[1] == 0:
        raise ValueError("endmembers must contain at least one mineral column.")

    # Validate mask
    if valid_mask is None:
        valid_mask = np.ones(spectrum.shape[0], dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask)

        if valid_mask.dtype != np.bool_:
            raise TypeError("valid_mask must contain Boolean values.")

        if valid_mask.ndim != 1:
            raise ValueError("valid_mask must be a 1D array.")

        if valid_mask.shape[0] != spectrum.shape[0]:
            raise ValueError(
                "valid_mask must have the same number of channels as spectrum."
            )

    # Exclude invalid and non-finite channels
    finite_channels = (
        np.isfinite(spectrum)
        & np.all(np.isfinite(endmembers), axis=1)
    )

    usable_channels = valid_mask & finite_channels

    if not np.any(usable_channels):
        raise ValueError("No valid finite wavelength channels available for fitting.")

    # Select usable channels
    observed_valid = spectrum[usable_channels]
    endmembers_valid = endmembers[usable_channels, :]

    # Non-negative least squares
    abundances, residual_norm = nnls(
        endmembers_valid,
        observed_valid
    )

    # Reconstruct full spectrum
    reconstructed_spectrum = endmembers @ abundances

    # Mark excluded channels as NaN
    reconstructed_spectrum[~usable_channels] = np.nan

    return abundances, reconstructed_spectrum

