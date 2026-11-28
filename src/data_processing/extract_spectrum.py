
from astropy.io import fits
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LOCATE PROJECT AND FITS FILE
# ==========================================

project_root = Path(__file__).resolve().parents[2]

fits_file = (
    project_root / "data" / "raw"
    / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

if not fits_file.exists():
    raise FileNotFoundError(f"FITS file not found: {fits_file}")

# ==========================================
# 2. EXTRACT SPECTRAL DATA AND METADATA
# ==========================================

with fits.open(fits_file) as hdul:
    reflectance = hdul[0].data[0].astype(float)
    wavelength = hdul[1].data.astype(float)

    header = hdul[0].header

# ==========================================
# 3. BASIC SPECTRUM INFORMATION
# ==========================================

print("\n===== SPECTRUM INFORMATION =====")

print("Number of wavelengths:", len(wavelength))
print("Number of reflectance values:", len(reflectance))

print(
    "Wavelength range:",
    np.nanmin(wavelength), "to",
    np.nanmax(wavelength), "micrometers"
)

print(
    "Reflectance range:",
    np.nanmin(reflectance), "to",
    np.nanmax(reflectance)
)

if len(wavelength) != len(reflectance):
    raise ValueError("Wavelength and reflectance lengths do not match!")

# ==========================================
# 4. OBSERVATION METADATA
# ==========================================

print("\n===== OBSERVATION METADATA =====")

print("Observation date:", header.get("MIDOBS", "Not available"))
print("Exposure time (seconds):", header.get("EXPOSEC", "Not available"))
print("Incidence angle:", header.get("INCIDANG", "Not available"))
print("Emission angle:", header.get("EMISSANG", "Not available"))
print("Phase angle:", header.get("PHASEANG", "Not available"))
print("Target:", header.get("BENNURDT", "Not available"))

# ==========================================
# 5. DATA QUALITY CHECKS
# ==========================================

print("\n===== DATA QUALITY =====")

negative = reflectance < 0
zero = reflectance == 0
positive = reflectance > 0
invalid = ~np.isfinite(reflectance)

print("Negative values:", np.sum(negative))
print("Zero values:", np.sum(zero))
print("Positive values:", np.sum(positive))
print("NaN / Infinite values:", np.sum(invalid))

negative_indices = np.where(negative)[0]

if len(negative_indices) > 0:

    first = negative_indices[0]

    print("\nFirst negative wavelength:", wavelength[first], "micrometers")
    print("I/F at that wavelength:", reflectance[first])

else:
    print("\nNo negative values found.")

print("\nFirst 10 I/F values:")
print(reflectance[:10])

print("\nLast 10 I/F values:")
print(reflectance[-10:])

# ==========================================
# 6. INSPECT FIRST NEGATIVE TRANSITION
# ==========================================

print("\n===== TRANSITION AROUND FIRST NEGATIVE VALUE =====")

if len(negative_indices) > 0:

    first = negative_indices[0]

    start = max(0, first - 10)
    end = min(len(reflectance), first + 11)

    for i in range(start, end):
        print(
            f"Index: {i:4d} | "
            f"Wavelength: {wavelength[i]:.5f} µm | "
            f"I/F: {reflectance[i]:.8f}"
        )

# ==========================================
# 7. INSPECT FINAL 13 CHANNELS
# ==========================================

print("\n===== FINAL 13 SPECTRAL CHANNELS =====")

start = max(0, len(wavelength) - 13)

for i in range(start, len(wavelength)):
    print(
        f"Index: {i:4d} | "
        f"Wavelength: {wavelength[i]:.5f} µm | "
        f"I/F: {reflectance[i]:.8f}"
    )

# ==========================================
# 8. PLOT ORIGINAL SPECTRUM
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    wavelength,
    reflectance,
    linewidth=0.8
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=0.8,
    label="I/F = 0"
)

plt.xlabel("Wavelength (micrometers)")
plt.ylabel("I/F (Radiance Factor)")

plt.title(
    "NASA OSIRIS-REx OVIRS Spectrum of Asteroid Bennu"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# ==========================================
# 9. SAVE GRAPH
# ==========================================

output_folder = project_root / "results" / "figures"

output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "bennu_ovirs_spectrum.png"

plt.savefig(output_file, dpi=300, bbox_inches="tight")

print("\n===== OUTPUT =====")
print("Graph saved successfully at:")
print(output_file)

plt.show()
