
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

# Project paths
project_root = Path(__file__).resolve().parents[2]
data_path = project_root / "data" / "processed"

wavelengths = np.load(data_path / "common_wavelengths.npy")
endmembers = np.load(data_path / "mineral_endmembers.npy")
valid_mask = np.load(data_path / "common_valid_wavelength_mask.npy")

mineral_names = ["calcite", "magnetite", "olivine", "serpentine"]

# Validate dimensions
assert wavelengths.shape == (619,)
assert endmembers.shape == (619, 4)
assert valid_mask.shape == (619,)

# Keep finite, valid channels
valid_mask = (
    valid_mask
    & np.isfinite(wavelengths)
    & np.all(np.isfinite(endmembers), axis=1)
)

# Requested wavelength intervals
ranges = {
    "1.8-4.0 um": (1.8, 4.0),
    "1.8-3.7 um": (1.8, 3.7),
}

pairwise_results = []
condition_results = []

for range_name, (lower, upper) in ranges.items():

    wavelength_mask = (
        valid_mask
        & (wavelengths >= lower)
        & (wavelengths <= upper)
    )

    matrix = endmembers[wavelength_mask, :]

    if matrix.shape[0] == 0:
        raise ValueError(f"No valid channels for {range_name}")

    # Normalize each endmember column using its L2 norm
    column_norms = np.linalg.norm(matrix, axis=0)

    if np.any(column_norms == 0):
        raise ValueError("An endmember has zero norm.")

    normalized_matrix = matrix / column_norms

    # Pairwise similarity and correlation
    for i, j in combinations(range(len(mineral_names)), 2):

        cosine_similarity = np.dot(
            normalized_matrix[:, i],
            normalized_matrix[:, j]
        )

        pearson_correlation = np.corrcoef(
            matrix[:, i],
            matrix[:, j]
        )[0, 1]

        pairwise_results.append({
            "wavelength_range": range_name,
            "mineral_1": mineral_names[i],
            "mineral_2": mineral_names[j],
            "cosine_similarity": cosine_similarity,
            "pearson_correlation": pearson_correlation,
            "valid_channels": matrix.shape[0],
        })

    # Normalized matrix condition number
    singular_values = np.linalg.svd(
        normalized_matrix,
        compute_uv=False
    )

    condition_number = np.linalg.cond(normalized_matrix)

    condition_results.append({
        "wavelength_range": range_name,
        "valid_channels": matrix.shape[0],
        "number_of_endmembers": matrix.shape[1],
        "condition_number_normalized": condition_number,
        "largest_singular_value": singular_values[0],
        "smallest_singular_value": singular_values[-1],
    })

    print("\n" + "=" * 65)
    print(f"ENDMEMBER ANALYSIS: {range_name}")
    print("=" * 65)

    print("\nNormalized endmember column norms:")
    for name, norm in zip(mineral_names, np.linalg.norm(normalized_matrix, axis=0)):
        print(f"{name:12s}: {norm:.10f}")

    print("\nPairwise similarities:")
    for result in pairwise_results:
        if result["wavelength_range"] == range_name:
            print(
                f'{result["mineral_1"]:12s} - '
                f'{result["mineral_2"]:12s} | '
                f'Cosine: {result["cosine_similarity"]:.8f} | '
                f'Pearson: {result["pearson_correlation"]:.8f}'
            )

    print(f"\nNormalized matrix condition number: {condition_number:.8f}")
    print(f"Largest singular value: {singular_values[0]:.8f}")
    print(f"Smallest singular value: {singular_values[-1]:.8f}")

# Save results
output_dir = project_root / "results" / "mineral_estimation"
output_dir.mkdir(parents=True, exist_ok=True)

pairwise_file = output_dir / "endmember_pairwise_similarity.csv"
condition_file = output_dir / "endmember_condition_numbers.csv"

pd.DataFrame(pairwise_results).to_csv(pairwise_file, index=False)
pd.DataFrame(condition_results).to_csv(condition_file, index=False)

print("\n" + "=" * 65)
print("ENDMEMBER SIMILARITY ANALYSIS COMPLETED")
print("Pairwise results:", pairwise_file)
print("Condition numbers:", condition_file)
