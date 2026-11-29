from astropy.io import fits
from pathlib import Path
import numpy as np

project_root = Path(__file__).resolve().parents[2]

fits_file = (
    project_root
    / "data"
    / "raw"
    / "ovirs_resampled_survey"
    / "20190307T172835S205_ovr_scil3a_calv2.fits"
)

with fits.open(fits_file) as hdul:
    data = hdul[0].data
    wavelengths = hdul[1].data

    radiance = data[0, 0, :]
    uncertainty = data[0, 1, :]
    quality = data[0, 2, :]

    print("WAVELENGTHS:", wavelengths.shape)

    for name, array in [
        ("Radiance", radiance),
        ("Uncertainty", uncertainty),
        ("Quality", quality)
    ]:
        print(f"\n{name}")
        print("First 10 values:", array[:10])
        print("Minimum:", np.nanmin(array))
        print("Maximum:", np.nanmax(array))
        print("NaN values:", np.isnan(array).sum())

relative_uncertainty = np.divide(
    uncertainty,
    radiance,
    out=np.full_like(uncertainty, np.nan),
    where=radiance != 0
) * 100

print("\nRELATIVE UNCERTAINTY")
print("Minimum:", np.min(relative_uncertainty), "%")
print("Maximum:", np.max(relative_uncertainty), "%")
print("Mean:", np.mean(relative_uncertainty), "%")
print("Median:", np.median(relative_uncertainty), "%")

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

plt.plot(wavelengths, relative_uncertainty)

plt.xlabel("Wavelength (μm)")
plt.ylabel("Relative Uncertainty (%)")
plt.title("OVIRS Bennu Spectrum: Relative Measurement Uncertainty")

plt.grid(True)
plt.tight_layout()

output_path = (
    project_root
    / "results"
    / "figures"
    / "bennu_relative_uncertainty.png"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=300)
plt.show()

print("Saved:", output_path)

l3c_file = (
    project_root
    / "data"
    / "raw"
    / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

with fits.open(l3c_file) as hdul:
    l3c_wavelengths = hdul[1].data

print("\nWAVELENGTH GRID COMPARISON")
print("L3a channels:", len(wavelengths))
print("L3c channels:", len(l3c_wavelengths))
print("Maximum difference:",
      np.max(np.abs(wavelengths - l3c_wavelengths)), "micrometers")
unique_values, counts = np.unique(
    quality,
    return_counts=True
)

print("\nQUALITY VALUE DISTRIBUTION")

for value, count in zip(unique_values, counts):
    print(f"Value: {value}, Count: {count}")