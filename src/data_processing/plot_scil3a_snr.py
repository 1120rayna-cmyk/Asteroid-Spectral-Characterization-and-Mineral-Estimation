import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import os

# Locate the FITS file
file_path = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "20190307T172835S205_ovr_scil3a_calv2.fits"
)

# Read the FITS data
with fits.open(file_path) as hdul:
    data = hdul[0].data
    wavelengths = hdul[1].data

    radiance = data[0, 0, :]
    uncertainty = data[0, 1, :]

# Calculate SNR
snr = radiance / uncertainty

# Plot SNR
plt.figure(figsize=(12, 5))

plt.plot(
    wavelengths,
    snr,
    color="blue",
    linewidth=1.2,
    label="SCIL3A SNR"
)

plt.axvspan(
    2.60, 3.20,
    color="lightskyblue",
    alpha=0.3,
    label="Hydration region"
)

plt.xlim(0.35, 4.53)
plt.ylim(25, 410)

plt.xticks(np.arange(0.5, 4.6, 0.5))
plt.yticks(np.arange(50, 401, 50))

plt.xlabel("Wavelength (μm)")
plt.ylabel("Signal-to-Noise Ratio")
plt.title("Noise Ratio")

plt.grid(True, alpha=0.3)
plt.legend(loc="upper left")

plt.tight_layout()
plt.savefig("results_scil3a_snr.png", dpi=300)
plt.show()

# Investigate the final 13 channels
print("\n===== LAST 30 CHANNELS =====")

for i in range(1363, 1393):
    print(
        f"{wavelengths[i]:.3f} μm | "
        f"Radiance: {radiance[i]:.10e} | "
        f"Uncertainty: {uncertainty[i]:.10e} | "
        f"SNR: {snr[i]:.4f}"
    )