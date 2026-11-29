
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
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

OUTPUT_DIR = ROOT / "results" / "data_processing"
OUTPUT_PATH = OUTPUT_DIR / "continuum_anchor_sensitivity.png"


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

    left_mask = (x >= 2.62) & (x <= 2.66)
    right_mask = (x >= 3.05) & (x <= 3.09)

    if not np.any(left_mask) or not np.any(right_mask):
        raise ValueError("No data points found in one or both anchor intervals.")

    left_x = np.mean(x[left_mask])
    right_x = np.mean(x[right_mask])

    print("\n===== CONTINUUM ANCHOR SENSITIVITY =====")
    print("Left anchor:", left_x)
    print("Right anchor:", right_x)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, y, alpha=0.3, label="Original spectrum")

    for window in [11, 15]:
        if window >= len(y):
            raise ValueError(f"Window {window} is too large for the data.")

        smoothed = savgol_filter(y, window_length=window, polyorder=2)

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
        minimum = band_values[minimum_index]
        depth = (1 - minimum) * 100

        print(f"\nSmoothing window: {window} channels")
        print("Band centre:", center, "micrometers")
        print("Band depth:", depth, "%")

        ax.plot(x, smoothed, label=f"Smoothed: {window} channels")

    ax.axvspan(2.62, 2.66, alpha=0.15, label="Left anchor interval")
    ax.axvspan(3.05, 3.09, alpha=0.15, label="Right anchor interval")

    ax.set_xlabel("Wavelength (micrometers)")
    ax.set_ylabel("I/F")
    ax.set_title("Hydration Band: Continuum Anchor Sensitivity")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300)
    plt.close(fig)

    print("\nPlot saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
