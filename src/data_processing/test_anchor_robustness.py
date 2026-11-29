from astropy.io import fits
import numpy as np
from scipy.signal import savgol_filter

filepath = r"C:\Users\ffgon\Downloads\20190307T172835S205_ovr_scil3c_calv2.fits"

with fits.open(filepath) as hdul:
    spectrum = hdul[0].data.flatten()
    wavelengths = hdul[1].data.flatten()

mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)
x = wavelengths[mask]
y = spectrum[mask]

# Candidate anchor interval combinations
anchor_tests = [
    ((2.625, 2.645), (3.045, 3.065)),
    ((2.625, 2.645), (3.075, 3.095)),
    ((2.645, 2.665), (3.045, 3.065)),
    ((2.645, 2.665), (3.075, 3.095)),
]

print("\n===== ANCHOR ROBUSTNESS TEST =====")

for window in [11, 15]:

    smoothed = savgol_filter(y, window_length=window, polyorder=2)

    print(f"\nSMOOTHING WINDOW: {window} CHANNELS")

    for left_range, right_range in anchor_tests:

        left_mask = (
            (x >= left_range[0]) & (x <= left_range[1])
        )
        right_mask = (
            (x >= right_range[0]) & (x <= right_range[1])
        )

        left_x = np.mean(x[left_mask])
        right_x = np.mean(x[right_mask])

        left_y = np.mean(smoothed[left_mask])
        right_y = np.mean(smoothed[right_mask])

        continuum = left_y + (
            (right_y - left_y) / (right_x - left_x)
        ) * (x - left_x)

        continuum_removed = smoothed / continuum

        band_mask = (x >= 2.68) & (x <= 2.85)

        band_x = x[band_mask]
        band_values = continuum_removed[band_mask]

        minimum_index = np.argmin(band_values)

        center = band_x[minimum_index]
        depth = (1 - band_values[minimum_index]) * 100

        print(
            f"Left {left_range}, Right {right_range} | "
            f"Centre: {center:.4f} µm | "
            f"Depth: {depth:.3f}%"
        )