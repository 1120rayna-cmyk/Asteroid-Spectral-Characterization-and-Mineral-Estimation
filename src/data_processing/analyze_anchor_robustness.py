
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

ANCHOR_TESTS = [
    ((2.625, 2.645), (3.045, 3.065)),
    ((2.625, 2.645), (3.075, 3.095)),
    ((2.645, 2.665), (3.045, 3.065)),
    ((2.645, 2.665), (3.075, 3.095)),
]

BAND_RANGE = (2.68, 2.85)
SMOOTHING_WINDOWS = [11, 15]
POLYORDER = 2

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
    spectrum = spectrum[valid]
    wavelengths = wavelengths[valid]

    mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)

    x = wavelengths[mask]
    y = spectrum[mask]

    if len(x) < max(SMOOTHING_WINDOWS):
        raise ValueError(
            "Insufficient valid channels for the requested smoothing."
        )

    if not np.all(np.diff(x) > 0):
        raise ValueError(
            "Wavelengths must be strictly increasing in the analysis range."
        )

    return x, y


def calculate_continuum(x, smoothed, left_range, right_range):
    left_mask = (
        (x >= left_range[0]) & (x <= left_range[1])
    )
    right_mask = (
        (x >= right_range[0]) & (x <= right_range[1])
    )

    if not np.any(left_mask):
        raise ValueError(f"No valid channels in left anchor {left_range}.")

    if not np.any(right_mask):
        raise ValueError(f"No valid channels in right anchor {right_range}.")

    left_x = np.mean(x[left_mask])
    right_x = np.mean(x[right_mask])

    if not right_x > left_x:
        raise ValueError("Right anchor must lie to the right of left anchor.")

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
            "Continuum contains zero or near-zero values; "
            "continuum removal is unsafe."
        )

    return continuum


def main():
    x, y = load_spectrum()

    band_mask = (
        (x >= BAND_RANGE[0]) & (x <= BAND_RANGE[1])
    )

    if not np.any(band_mask):
        raise ValueError(
            f"No valid channels found in hydration band "
            f"{BAND_RANGE[0]}–{BAND_RANGE[1]} µm."
        )

    band_x = x[band_mask]

    print("\n===== ANCHOR ROBUSTNESS ANALYSIS =====")
    print(f"Valid hydration-band channels: {len(band_x)}")

    successful_combinations = 0
    total_combinations = len(SMOOTHING_WINDOWS) * len(ANCHOR_TESTS)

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

        print(f"\nSMOOTHING WINDOW: {window} CHANNELS")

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
                depth = (1 - band_values[minimum_index]) * 100

                successful_combinations += 1

                print(
                    f"Left {left_range}, Right {right_range} | "
                    f"Centre: {center:.4f} µm | "
                    f"Depth: {depth:.3f}%"
                )

            except ValueError as error:
                print(
                    f"Skipping anchors {left_range}, {right_range}: {error}"
                )

    print(
        f"\nSuccessful combinations: "
        f"{successful_combinations}/{total_combinations}"
    )


if __name__ == "__main__":
    main()
