import numpy as np
from astropy.io import fits
import os

downloads = os.path.join(os.path.expanduser("~"), "Downloads")

scil3a_path = os.path.join(
    downloads, "20190307T172835S205_ovr_scil3a_calv2.fits"
)

scil3c_path = os.path.join(
    downloads, "20190307T172835S205_ovr_scil3c_calv2.fits"
)

# Read SCIL3A
with fits.open(scil3a_path) as hdul:
    data_a = hdul[0].data
    wavelengths_a = hdul[1].data

    radiance = data_a[0, 0, :]
    uncertainty = data_a[0, 1, :]

# Read SCIL3C
with fits.open(scil3c_path) as hdul:
    data_c = hdul[0].data
    wavelengths_c = hdul[1].data

    iof = data_c[0, :]

# Compare final 30 channels
print("\n===== SCIL3A vs SCIL3C: FINAL 30 CHANNELS =====")

for i in range(1363, 1393):
    print(
        f"{wavelengths_a[i]:.3f} μm | "
        f"Radiance: {radiance[i]:.10e} | "
        f"Uncertainty: {uncertainty[i]:.10e} | "
        f"SNR: {radiance[i] / uncertainty[i]:.2f} | "
        f"SCIL3C I/F: {iof[i]:.10e}"
    )