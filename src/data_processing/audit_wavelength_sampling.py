from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

MINERAL_FOLDER = (
    ROOT
    / "data"
    / "raw"
    / "mineral_reference"
    / "selected"
)

MINERAL_FILES = {
    "calcite": "calcite.tab.txt",
    "magnetite": "magnetite.tab.txt",
    "olivine": "olivine.tab.txt",
    "serpentine": "serpentine.tab",
}


for mineral, filename in MINERAL_FILES.items():

    path = MINERAL_FOLDER / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing mineral file: {path}")

    rows = []

    with open(path, "r", errors="ignore") as f:

        next(f, None)

        for line in f:

            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0]) / 1000.0
                reflectance = float(parts[1])
            except ValueError:
                continue

            if (
                np.isfinite(wavelength)
                and np.isfinite(reflectance)
            ):
                rows.append((wavelength, reflectance))

    data = np.asarray(rows, dtype=float)

    if data.ndim != 2 or len(data) < 2:
        raise ValueError(f"Insufficient valid samples: {mineral}")

    wavelengths = np.sort(data[:, 0])

    unique_wavelengths, counts = np.unique(
        wavelengths,
        return_counts=True
    )

    gaps = np.diff(unique_wavelengths)

    print(f"\n{'=' * 50}")
    print(f" {mineral.upper()}")
    print(f"{'=' * 50}")

    print("Original valid samples:", len(wavelengths))
    print("Unique wavelengths:", len(unique_wavelengths))

    print(
        "Duplicate wavelength entries:",
        len(wavelengths) - len(unique_wavelengths)
    )

    print("Minimum spacing (µm):", np.min(gaps))
    print("Median spacing (µm):", np.median(gaps))
    print("Maximum spacing (µm):", np.max(gaps))

    # Largest gaps across the complete spectrum
    largest_indices = np.argsort(gaps)[-5:][::-1]

    print("\nFive largest gaps across full spectrum:")

    for idx in largest_indices:
        print(
            f"  {unique_wavelengths[idx]:.6f} -> "
            f"{unique_wavelengths[idx + 1]:.6f} µm "
            f"(gap = {gaps[idx]:.6f} µm)"
        )

    # Focused analysis range: 1.8–4.0 µm
    analysis_mask = (
        (unique_wavelengths >= 1.8)
        & (unique_wavelengths <= 4.0)
    )

    analysis_wavelengths = unique_wavelengths[analysis_mask]

    if len(analysis_wavelengths) < 2:
        raise ValueError(
            f"Insufficient samples in 1.8–4.0 µm range: {mineral}"
        )

    analysis_gaps = np.diff(analysis_wavelengths)

    print("\nAnalysis range: 1.8–4.0 µm")
    print("Samples:", len(analysis_wavelengths))
    print("Minimum spacing (µm):", np.min(analysis_gaps))
    print("Median spacing (µm):", np.median(analysis_gaps))
    print("Maximum spacing (µm):", np.max(analysis_gaps))

    largest_analysis_indices = np.argsort(
        analysis_gaps
    )[-5:][::-1]

    print("\nFive largest gaps in analysis range:")

    for idx in largest_analysis_indices:
        print(
            f"  {analysis_wavelengths[idx]:.6f} -> "
            f"{analysis_wavelengths[idx + 1]:.6f} µm "
            f"(gap = {analysis_gaps[idx]:.6f} µm)"
        )

    # Additional inspection around the serpentine splice
    if mineral == "serpentine":

        splice_mask = (
            (unique_wavelengths >= 2.9)
            & (unique_wavelengths <= 3.3)
        )

        splice_wavelengths = unique_wavelengths[splice_mask]
        splice_gaps = np.diff(splice_wavelengths)

        print("\nSerpentine splice inspection: 2.9–3.3 µm")
        print("Samples:", len(splice_wavelengths))

        print(
            "Maximum spacing (µm):",
            np.max(splice_gaps)
        )

        largest_splice_indices = np.argsort(
            splice_gaps
        )[-5:][::-1]

        print("Five largest gaps around splice:")

        for idx in largest_splice_indices:
            print(
                f"  {splice_wavelengths[idx]:.6f} -> "
                f"{splice_wavelengths[idx + 1]:.6f} µm "
                f"(gap = {splice_gaps[idx]:.6f} µm)"
            )