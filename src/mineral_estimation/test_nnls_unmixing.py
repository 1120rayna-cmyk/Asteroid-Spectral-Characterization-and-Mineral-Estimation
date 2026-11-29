
import numpy as np

from nnls_unmixing import (
    estimate_abundances,
    MINERAL_NAMES
)


# ==========================================
# 1. CREATE SYNTHETIC DATA
# ==========================================

rng = np.random.default_rng(42)

n_channels = 619
n_minerals = 4

# Generate artificial mineral reference spectra
endmembers = rng.uniform(
    0.1, 1.0,
    size=(n_channels, n_minerals)
)

# Known mineral contributions
true_abundances = np.array([
    0.20,
    0.30,
    0.10,
    0.40
])

# Generate an artificial observed spectrum
synthetic_spectrum = endmembers @ true_abundances


# ==========================================
# 2. CREATE VALIDITY MASK
# ==========================================

valid_mask = np.ones(n_channels, dtype=bool)

# Artificially exclude two wavelength channels
valid_mask[10] = False
valid_mask[200] = False


# ==========================================
# 3. RUN NNLS ESTIMATION
# ==========================================

estimated_abundances, reconstructed_spectrum = (
    estimate_abundances(
        synthetic_spectrum,
        endmembers,
        valid_mask
    )
)


# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

print("SYNTHETIC NNLS TEST")
print("===================")

print("\nMineral contributions:")

for i, mineral in enumerate(MINERAL_NAMES):
    print(
        f"{mineral}: "
        f"True = {true_abundances[i]:.4f}, "
        f"Estimated = {estimated_abundances[i]:.4f}"
    )


# ==========================================
# 5. CALCULATE RECONSTRUCTION ERROR
# ==========================================

valid_residuals = (
    synthetic_spectrum[valid_mask]
    - reconstructed_spectrum[valid_mask]
)

rmse = np.sqrt(np.mean(valid_residuals ** 2))

print("\nReconstruction RMSE:", rmse)


# ==========================================
# 6. VERIFY TEST RESULTS
# ==========================================

assert np.allclose(
    estimated_abundances,
    true_abundances,
    atol=1e-6
), "NNLS failed to recover the known coefficients!"

assert np.all(estimated_abundances >= 0), (
    "Negative coefficients detected!"
)

assert np.isnan(reconstructed_spectrum[~valid_mask]).all(), (
    "Invalid channels were not marked as NaN!"
)

assert np.isfinite(reconstructed_spectrum[valid_mask]).all()

print("\nAll synthetic NNLS tests passed!")

