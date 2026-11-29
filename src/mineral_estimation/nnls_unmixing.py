
import numpy as np
from scipy.optimize import nnls


# Mineral order must match mineral_endmembers.npy
MINERAL_NAMES = [
    "calcite",
    "magnetite",
    "olivine",
    "serpentine"
]


def estimate_abundances(spectrum, endmembers, valid_mask=None):
    """
    Estimate non-negative mineral contributions using NNLS.

    Parameters
    ----------
    spectrum : numpy.ndarray
        Observed spectrum with shape (n_channels,).

    endmembers : numpy.ndarray
        Mineral reference matrix with shape
        (n_channels, n_minerals).

    valid_mask : numpy.ndarray, optional
        Boolean array with shape (n_channels,).
        True indicates a valid wavelength channel.

    Returns
    -------
    abundances : numpy.ndarray
        Non-negative fitted coefficients with shape
        (n_minerals,).

    reconstructed_spectrum : numpy.ndarray
        Reconstructed spectrum with shape (n_channels,).
        Invalid channels are represented by NaN.

    Notes
    -----
    - Uses Non-Negative Least Squares (NNLS).
    - No normalization or scaling is applied.
    - Negative coefficients are not permitted.
    - Invalid and non-finite channels are excluded.
    - Coefficients are fitted contributions, not automatically
      physical mineral abundance percentages.
    """

    spectrum = np.asarray(spectrum, dtype=float)
    endmembers = np.asarray(endmembers, dtype=float)

    # Check input dimensions
    if spectrum.ndim != 1:
        raise ValueError("Spectrum must be a 1D array.")

    if endmembers.ndim != 2:
        raise ValueError("Endmembers must be a 2D array.")

    if spectrum.shape[0] != endmembers.shape[0]:
        raise ValueError(
            "Spectrum and endmembers must have "
            "the same number of wavelength channels."
        )

    n_channels = spectrum.shape[0]

    # Create or validate the validity mask
    if valid_mask is None:
        valid_mask = np.ones(n_channels, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)

        if valid_mask.shape != (n_channels,):
            raise ValueError(
                "Validity mask must have shape (n_channels,)."
            )

    # Exclude channels containing NaN or infinity
    finite_channels = (
        np.isfinite(spectrum)
        & np.all(np.isfinite(endmembers), axis=1)
    )

    usable_channels = valid_mask & finite_channels

    if not np.any(usable_channels):
        raise ValueError("No valid wavelength channels available.")

    # Select only valid rows from both inputs
    observed_valid = spectrum[usable_channels]
    endmembers_valid = endmembers[usable_channels, :]

    # Perform Non-Negative Least Squares
    abundances, residual_norm = nnls(
        endmembers_valid,
        observed_valid
    )

    # Reconstruct the complete spectrum
    reconstructed_spectrum = endmembers @ abundances

    # Mark excluded channels as NaN
    reconstructed_spectrum[~usable_channels] = np.nan

    return abundances, reconstructed_spectrum
