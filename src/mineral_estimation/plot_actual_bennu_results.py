
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
RESULTS_DIR = Path("results/mineral_estimation")
DATA_DIR = Path("data/processed")

# Load actual Bennu data
wavelengths = np.load(DATA_DIR / "common_wavelengths.npy")
observed = np.load(DATA_DIR / "common_bennu_spectrum.npy")

# Load NNLS results
reconstructed = np.load(
    RESULTS_DIR / "actual_bennu_reconstruction.npy"
)

residuals = np.load(
    RESULTS_DIR / "actual_bennu_residuals.npy"
)

coefficients_df = pd.read_csv(
    RESULTS_DIR / "actual_bennu_coefficients.csv"
)

# Create output directory if needed
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Observed vs reconstructed spectrum
plt.figure(figsize=(12, 6))

plt.plot(
    wavelengths,
    observed,
    label="Observed Bennu Spectrum",
    linewidth=1.5
)

plt.plot(
    wavelengths,
    reconstructed,
    label="NNLS Reconstructed Spectrum",
    linewidth=1.5
)

plt.xlabel("Wavelength (μm)")
plt.ylabel("Reflectance / I/F")
plt.title("Bennu Observed vs NNLS Reconstructed Spectrum")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "actual_bennu_reconstruction.png",
    dpi=300
)
plt.close()


# 2. Residual plot
plt.figure(figsize=(12, 6))

plt.plot(
    wavelengths,
    residuals,
    linewidth=1.2
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Wavelength (μm)")
plt.ylabel("Residual (Observed - Reconstructed)")
plt.title("Bennu NNLS Reconstruction Residuals")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "actual_bennu_residuals.png",
    dpi=300
)
plt.close()


# 3. Mineral coefficient plot
plt.figure(figsize=(9, 6))

plt.bar(
    coefficients_df["mineral"],
    coefficients_df["estimated_coefficient"]
)

plt.xlabel("Mineral")
plt.ylabel("NNLS Coefficient")
plt.title("Estimated Bennu Mineral Coefficients")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "actual_bennu_coefficients.png",
    dpi=300
)
plt.close()

print("All three plots generated successfully!")

print("\nSaved plots:")
print(RESULTS_DIR / "actual_bennu_reconstruction.png")
print(RESULTS_DIR / "actual_bennu_residuals.png")
print(RESULTS_DIR / "actual_bennu_coefficients.png")
