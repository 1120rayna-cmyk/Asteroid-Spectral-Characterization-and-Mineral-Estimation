
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. LOCATE PROJECT AND LOAD DATA
# ==========================================

project_root = Path(__file__).resolve().parents[2]

data_path = project_root / "data" / "processed"

wavelengths = np.load(data_path / "common_wavelengths.npy")
bennu = np.load(data_path / "common_bennu_spectrum.npy")
endmembers = np.load(data_path / "mineral_endmembers.npy")
mask = np.load(data_path / "common_valid_wavelength_mask.npy")

# Mineral column order from metadata
mineral_names = [
    "Calcite",
    "Magnetite",
    "Olivine",
    "Serpentine"
]

# ==========================================
# 2. VERIFY DATA DIMENSIONS
# ==========================================

assert wavelengths.shape == (619,)
assert bennu.shape == (619,)
assert endmembers.shape == (619, 4)
assert mask.shape == (619,)

# Use only valid wavelength channels
wavelengths = wavelengths[mask]
bennu = bennu[mask]
endmembers = endmembers[mask, :]

# ==========================================
# 3. CREATE OUTPUT DIRECTORY
# ==========================================

output_dir = project_root / "results" / "mineral_estimation"
output_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 4. PLOT SPECTRA
# ==========================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 9),
    sharex=True
)

# Top graph: Bennu spectrum
axes[0].plot(
    wavelengths,
    bennu,
    label="Bennu",
    linewidth=1.5
)

axes[0].set_title("Bennu Observed Spectrum")
axes[0].set_ylabel("I/F")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Bottom graph: Mineral reference spectra
for i in range(len(mineral_names)):
    axes[1].plot(
        wavelengths,
        endmembers[:, i],
        label=mineral_names[i],
        linewidth=1.3
    )

axes[1].set_title("Mineral Reference Spectra")
axes[1].set_xlabel("Wavelength (μm)")
axes[1].set_ylabel("Reflectance")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# ==========================================
# 5. FINALIZE AND SAVE
# ==========================================

fig.suptitle(
    "Bennu and Mineral Reference Spectral Analysis",
    fontsize=14
)

plt.tight_layout()

output_file = output_dir / "spectral_comparison.png"

plt.savefig(output_file, dpi=300, bbox_inches="tight")

print("Spectral comparison completed!")
print("Graph saved at:", output_file)

plt.show()
