
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[2]

FITS_PATH = (
    ROOT
    / "data"
    / "raw"
    / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

anchor_tests = [
    ((2.625, 2.645), (3.045, 3.065)),
    ((2.625, 2.645), (3.075, 3.095)),
    ((2.645, 2.665), (3.045, 3.065)),
    ((2.645, 2.665), (3.075, 3.095)),
]


def load_spectrum():
    if not FITS_PATH.exists():
        raise FileNotFoundError(f"FITS file not found: {FITS_PATH}")

    with fits.open(FITS_PATH) as hdul:
        spectrum = np.asarray(hdul[0].data).flatten().astype(float)
        wavelengths = np.asarray(hdul[1].data).flatten().astype(float)

    if spectrum.shape != wavelengths.shape:
        raise ValueError("Spectrum and wavelength arrays have different shapes.")

    valid = np.isfinite(spectrum) & np.isfinite(wavelengths)
    spectrum = spectrum[valid]
    wavelengths = wavelengths[valid]

    mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)

    x = wavelengths[mask]
    y = spectrum[mask]

    if len(x) < 15:
        raise ValueError("Insufficient channels for the requested smoothing.")

    return x, y


def main():
    x, y = load_spectrum()

    print("\n===== ANCHOR ROBUSTNESS ANALYSIS =====")

    for window in [11, 15]:
        if window >= len(y):
            raise ValueError(f"Window {window} is too large for the data.")

        smoothed = savgol_filter(y, window_length=window, polyorder=2)

        print(f"\nSMOOTHING WINDOW: {window} CHANNELS")

        for left_range, right_range in anchor_tests:
            left_mask = (
                (x >= left_range[0]) & (x <= left_range[1])
            )
            right_mask = (
                (x >= right_range[0]) & (x <= right_range[1])
            )

            if not np.any(left_mask) or not np.any(right_mask):
                print(f"Skipping anchors: {left_range}, {right_range}")
                continue

            left_x = np.mean(x[left_mask])
            right_x = np.mean(x[right_mask])

            left_y = np.mean(smoothed[left_mask])
            right_y = np.mean(smoothed[right_mask])

            continuum = left_y + (
                (right_y - left_y) / (right_x - left_x)
            ) * (x - left_x)

            if np.any(continuum == 0):
                raise ValueError("Zero-valued continuum encountered.")

            continuum_removed = smoothed / continuum

            band_mask = (x >= 2.68) & (x <= 2.85)

            band_x = x[band_mask]
            band_values = continuum_removed[band_mask]

            minimum_index = np.argmin(band_values)

            center = band_x[minimum_index]
            depth = (1 - band_values[minimum_index]) * 100

            print(
                f"Left {left_range}, Right {right_range} | "
                f"Centre: {center:.4f} um | "
                f"Depth: {depth:.3f}%"
            )


if __name__ == "__main__":
    main()
