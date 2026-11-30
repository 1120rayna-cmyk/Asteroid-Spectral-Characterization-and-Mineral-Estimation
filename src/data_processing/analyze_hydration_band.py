
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load Bennu spectrum
filepath = r"C:\Users\ffgon\Downloads\20190307T172835S205_ovr_scil3c_calv2.fits"

with fits.open(filepath) as hdul:
    spectrum = hdul[0].data.flatten()
    wavelengths = hdul[1].data.flatten()

# Select hydration feature region
mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)

x = wavelengths[mask]
y = spectrum[mask]

# Define continuum using two wavelength endpoints
left_wave = 2.60
right_wave = 3.20

left_index = np.argmin(np.abs(x - left_wave))
right_index = np.argmin(np.abs(x - right_wave))

left_y = y[left_index]
right_y = y[right_index]

# Linear continuum
continuum = left_y + (
    (right_y - left_y) *
    (x - x[left_index]) /
    (x[right_index] - x[left_index])
)

# Continuum removal
continuum_removed = y / continuum

# Absorption minimum
minimum_index = np.argmin(continuum_removed)

band_center = x[minimum_index]
minimum_value = continuum_removed[minimum_index]

# Band depth
band_depth = (1 - minimum_value) * 100

# Half-depth level for FWHM
half_depth = 1 - (1 - minimum_value) / 2

below_half = np.where(continuum_removed <= half_depth)[0]

if len(below_half) >= 2:
    fwhm = x[below_half[-1]] - x[below_half[0]]
else:
    fwhm = np.nan

# Results
print("\n===== HYDRATION BAND ANALYSIS =====")

print("Band centre:", band_center, "micrometers")
print("Minimum continuum-removed value:", minimum_value)
print("Band depth:", band_depth, "%")
print("Half-depth level:", half_depth)
print("Approximate FWHM:", fwhm, "micrometers")

# Plot original spectrum and continuum
plt.figure(figsize=(11, 5))
plt.plot(x, y, label="Bennu spectrum")
plt.plot(x, continuum, "--", label="Linear continuum")
plt.xlabel("Wavelength (micrometers)")
plt.ylabel("I/F")
plt.title("Bennu Hydration Band with Continuum")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/figures/bennu_hydration_continuum.png", dpi=300)
plt.show()

# Plot continuum-removed spectrum
plt.figure(figsize=(11, 5))
plt.plot(x, continuum_removed, label="Continuum removed")
plt.axvline(band_center, linestyle="--",
            label=f"Band centre: {band_center:.4f} µm")
plt.axhline(1, linestyle=":", color="black")
plt.xlabel("Wavelength (micrometers)")
plt.ylabel("Continuum-removed I/F")
plt.title("Bennu Hydration Absorption Feature")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/figures/bennu_hydration_band.png", dpi=300)
plt.show()
