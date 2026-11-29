from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

filepath = r"C:\Users\ffgon\Downloads\20190307T172835S205_ovr_scil3c_calv2.fits"

with fits.open(filepath) as hdul:
    spectrum = hdul[0].data.flatten()
    wavelengths = hdul[1].data.flatten()

# Select hydration-band region
mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)
x = wavelengths[mask]
y = spectrum[mask]

# Provisional continuum shoulder intervals
left_mask = (x >= 2.62) & (x <= 2.66)
right_mask = (x >= 3.05) & (x <= 3.09)

left_x = np.mean(x[left_mask])
right_x = np.mean(x[right_mask])

print("\n===== CONTINUUM ANCHOR SENSITIVITY =====")
print("Left anchor:", left_x)
print("Right anchor:", right_x)

plt.figure(figsize=(12, 6))
plt.plot(x, y, alpha=0.3, label="Original spectrum")

for window in [11, 15]:

    smoothed = savgol_filter(y, window_length=window, polyorder=2)

    left_y = np.mean(smoothed[left_mask])
    right_y = np.mean(smoothed[right_mask])

    continuum = left_y + (
        (right_y - left_y) / (right_x - left_x)
    ) * (x - left_x)

    continuum_removed = smoothed / continuum

    # Restrict minimum search to the absorption feature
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

    plt.plot(x, smoothed, label=f"Smoothed: {window} channels")

plt.axvspan(2.62, 2.66, alpha=0.15, label="Left anchor interval")
plt.axvspan(3.05, 3.09, alpha=0.15, label="Right anchor interval")

plt.xlabel("Wavelength (micrometers)")
plt.ylabel("I/F")
plt.title("Hydration Band: Continuum Anchor Sensitivity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/figures/continuum_anchor_sensitivity.png", dpi=300)
plt.show()