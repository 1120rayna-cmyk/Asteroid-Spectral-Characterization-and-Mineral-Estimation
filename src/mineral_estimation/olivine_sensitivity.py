import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import nnls

# Project paths
project_root = Path(__file__).resolve().parents[2]
data_path = project_root / "data" / "processed"

wavelengths = np.load(data_path / "common_wavelengths.npy")
bennu = np.load(data_path / "common_bennu_spectrum.npy")
endmembers = np.load(data_path / "mineral_endmembers.npy")
valid_mask = np.load(data_path / "common_valid_wavelength_mask.npy")

mineral_names = ["calcite", "magnetite", "olivine", "serpentine"]
olivine_index = mineral_names.index("olivine")

# Validate input dimensions
assert wavelengths.shape == (619,)
assert bennu.shape == (619,)
assert endmembers.shape == (619, 4)
assert valid_mask.shape == (619,)

# Use only valid, finite channels
valid_mask = (
    valid_mask
    & np.isfinite(wavelengths)
    & np.isfinite(bennu)
    & np.all(np.isfinite(endmembers), axis=1)
)

def run_fit(label, wavelength_mask, mineral_indices):
    """Run NNLS for a selected wavelength range and mineral subset."""

    channel_mask = valid_mask & wavelength_mask

    A = endmembers[channel_mask][:, mineral_indices]
    y = bennu[channel_mask]

    coefficients, _ = nnls(A, y)
    reconstructed = A @ coefficients
    residuals = y - reconstructed

    rmse = np.sqrt(np.mean(residuals ** 2))
    mae = np.mean(np.abs(residuals))

    result = {
        "experiment": label,
        "channels": len(y),
        "minerals_used": ", ".join(
            mineral_names[i] for i in mineral_indices
        ),
        "olivine_coefficient": 0.0,
        "rmse": rmse,
        "mae": mae,
    }

    for i, coefficient in zip(mineral_indices, coefficients):
        if i == olivine_index:
            result["olivine_coefficient"] = coefficient

    print(f"\n{label}")
    print("-" * 55)

    for i, coefficient in zip(mineral_indices, coefficients):
        print(f"{mineral_names[i]:12s}: {coefficient:.10f}")

    print(f"RMSE: {rmse:.10f}")
    print(f"MAE:  {mae:.10f}")

    return result


# Wavelength ranges
full_range = (
    (wavelengths >= 1.8)
    & (wavelengths <= 4.0)
)

restricted_range = (
    (wavelengths >= 1.8)
    & (wavelengths <= 3.7)
)

all_minerals = [0, 1, 2, 3]

results = []

# 1. Original full-range fit
results.append(
    run_fit("All four minerals: 1.8-4.0 um",
            full_range, all_minerals)
)

# 2. Restricted wavelength fit
results.append(
    run_fit("All four minerals: 1.8-3.7 um",
            restricted_range, all_minerals)
)

# 3. Olivine fitted individually
results.append(
    run_fit("Olivine only: 1.8-4.0 um",
            full_range, [olivine_index])
)

results.append(
    run_fit("Olivine only: 1.8-3.7 um",
            restricted_range, [olivine_index])
)

# 4. Fit without olivine
without_olivine = [0, 1, 3]

results.append(
    run_fit("Without olivine: 1.8-4.0 um",
            full_range, without_olivine)
)

results.append(
    run_fit("Without olivine: 1.8-3.7 um",
            restricted_range, without_olivine)
)

# 5. Leave-one-out tests:
# Remove each other mineral individually and retain olivine.
for excluded_index in [0, 1, 3]:
    selected = [
        i for i in all_minerals if i != excluded_index
    ]

    results.append(
        run_fit(
            f"Exclude {mineral_names[excluded_index]}: 1.8-4.0 um",
            full_range,
            selected
        )
    )

    results.append(
        run_fit(
            f"Exclude {mineral_names[excluded_index]}: 1.8-3.7 um",
            restricted_range,
            selected
        )
    )

# Save results
output_dir = project_root / "results" / "mineral_estimation"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "olivine_sensitivity.csv"

pd.DataFrame(results).to_csv(output_file, index=False)

print("\n" + "=" * 55)
print("OLIVINE SENSITIVITY ANALYSIS COMPLETED")
print("Results saved to:", output_file)