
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

OUTPUT_PATH = (
    ROOT
    / "results"
    / "data_processing"
    / "continuum_anchor_sensitivity.png"
)

ANCHOR_TESTS = [
    ((2.625, 2.645), (3.045, 3.065)),
    ((2.625, 2.645), (3.075, 3.095)),
    ((2.645, 2.665), (3.045, 3.065)),
    ((2.645, 2.665), (3.075, 3.095)),
]

SMOOTHING_WINDOWS = [11, 15]
POLYORDER = 2

BAND_RANGE = (2.68, 2.85)

ABSOLUTE_CONTINUUM_TOLERANCE = 1e-8
RELATIVE_CONTINUUM_TOLERANCE = 1e-6


def load_spectrum():
    if not FITS_PATH.exists():
        raise FileNotFoundError(f"FITS file not found: {FITS_PATH}")

    with fits.open(FITS_PATH) as hdul:
        spectrum = np.asarray(hdul[0].data).flatten().astype(float)
        wavelengths = np.asarray(hdul[1].data).flatten().astype(float)

    if spectrum.shape != wavelengths.shape:
        raise ValueError(
            "Spectrum and wavelength arrays have different shapes."
        )

    valid = np.isfinite(spectrum) & np.isfinite(wavelengths)

    wavelengths = wavelengths[valid]
    spectrum = spectrum[valid]

    mask = (
        (wavelengths >= 2.60)
        & (wavelengths <= 3.20)
    )

    x = wavelengths[mask]
    y = spectrum[mask]

    if len(x) < max(SMOOTHING_WINDOWS):
        raise ValueError(
            "Insufficient valid channels for smoothing."
        )

    if not np.all(np.diff(x) > 0):
        raise ValueError(
            "Wavelengths must be strictly increasing."
        )

    band_mask = (
        (x >= BAND_RANGE[0])
        & (x <= BAND_RANGE[1])
    )

    if not np.any(band_mask):
        raise ValueError(
            "No valid channels found in the hydration-band region."
        )

    return x, y, band_mask


def calculate_continuum(x, smoothed, left_range, right_range):
    left_mask = (
        (x >= left_range[0])
        & (x <= left_range[1])
    )

    right_mask = (
        (x >= right_range[0])
        & (x <= right_range[1])
    )

    if not np.any(left_mask):
        raise ValueError(f"No channels in left anchor {left_range}.")

    if not np.any(right_mask):
        raise ValueError(f"No channels in right anchor {right_range}.")

    left_x = np.mean(x[left_mask])
    right_x = np.mean(x[right_mask])

    if right_x <= left_x:
        raise ValueError(
            "Right anchor must lie to the right of left anchor."
        )

    left_y = np.mean(smoothed[left_mask])
    right_y = np.mean(smoothed[right_mask])

    continuum = left_y + (
        (right_y - left_y) / (right_x - left_x)
    ) * (x - left_x)

    if not np.all(np.isfinite(continuum)):
        raise ValueError("Non-finite continuum values encountered.")

    scale = np.max(np.abs(continuum))

    tolerance = max(
        ABSOLUTE_CONTINUUM_TOLERANCE,
        RELATIVE_CONTINUUM_TOLERANCE * scale,
    )

    if np.any(np.abs(continuum) <= tolerance):
        raise ValueError(
            "Zero or near-zero continuum values encountered."
        )

    return continuum


def main():
    x, y, band_mask = load_spectrum()

    band_x = x[band_mask]

    print("\n===== CONTINUUM ANCHOR SENSITIVITY =====")
    print(f"Valid hydration-band channels: {len(band_x)}")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(12, 10),
        sharex=True,
    )

    # First panel: original and smoothed spectra
    ax1.plot(
        x,
        y,
        alpha=0.4,
        label="Original Bennu spectrum",
    )

    smoothed_spectra = {}

    for window in SMOOTHING_WINDOWS:
        if window > len(y):
            raise ValueError(
                f"Smoothing window {window} exceeds available channels."
            )

        smoothed = savgol_filter(
            y,
            window_length=window,
            polyorder=POLYORDER,
        )

        smoothed_spectra[window] = smoothed

        ax1.plot(
            x,
            smoothed,
            label=f"Smoothed: {window} channels",
        )

    # Display anchor regions
    ax1.axvspan(
        2.625, 2.645,
        alpha=0.12,
        label="Left anchor option 1",
    )

    ax1.axvspan(
        2.645, 2.665,
        alpha=0.12,
        label="Left anchor option 2",
    )

    ax1.axvspan(
        3.045, 3.065,
        alpha=0.12,
        label="Right anchor option 1",
    )

    ax1.axvspan(
        3.075, 3.095,
        alpha=0.12,
        label="Right anchor option 2",
    )

    ax1.set_ylabel("Reflectance (I/F)")
    ax1.set_title("Original and Smoothed Bennu Hydration Spectrum")
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    # Second panel: continuum-removed spectra
    successful_tests = 0

    print("\n===== CONTINUUM-REMOVED RESULTS =====")

    for window, smoothed in smoothed_spectra.items():

        for left_range, right_range in ANCHOR_TESTS:

            try:
                continuum = calculate_continuum(
                    x,
                    smoothed,
                    left_range,
                    right_range,
                )

                continuum_removed = smoothed / continuum
                band_values = continuum_removed[band_mask]

                if not np.all(np.isfinite(band_values)):
                    raise ValueError(
                        "Non-finite continuum-removed band values."
                    )

                minimum_index = np.argmin(band_values)

                center = band_x[minimum_index]
                minimum = band_values[minimum_index]
                depth = (1 - minimum) * 100

                label = (
                    f"W{window} | "
                    f"L{left_range[0]:.3f} | "
                    f"R{right_range[0]:.3f}"
                )

                ax2.plot(
                    x,
                    continuum_removed,
                    label=label,
                    alpha=0.85,
                )

                successful_tests += 1

                print(
                    f"{label} | "
                    f"Centre: {center:.4f} µm | "
                    f"Depth: {depth:.3f}%"
                )

            except ValueError as error:
                print(
                    f"Skipping W{window}, "
                    f"left={left_range}, right={right_range}: {error}"
                )

    if successful_tests == 0:
        raise ValueError(
            "No valid continuum-removal combinations were completed."
        )

    ax2.axhline(
        1.0,
        linestyle="--",
        alpha=0.6,
        label="Continuum level",
    )

    ax2.axvspan(
        BAND_RANGE[0],
        BAND_RANGE[1],
        alpha=0.08,
        label="Hydration-band search region",
    )

    ax2.set_xlabel("Wavelength (µm)")
    ax2.set_ylabel("Continuum-removed reflectance")
    ax2.set_title("Continuum-Removed Spectra: Anchor and Smoothing Sensitivity")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)

    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSuccessful combinations: {successful_tests}/8")
    print(f"Plot saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
