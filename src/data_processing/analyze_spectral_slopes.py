
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/raw/mineral_reference/selected")

minerals = {
    "Calcite": "calcite.tab.txt",
    "Magnetite": "magnetite.tab.txt",
    "Olivine": "olivine.tab.txt",
    "Serpentine": "serpentine.tab.txt",
}

for mineral, filename in minerals.items():

    data = []

    with open(DATA_DIR / filename, "r",
              encoding="utf-8", errors="ignore") as file:

        for line in file:
            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0])
                reflectance = float(parts[1])

                if np.isfinite(wavelength) and np.isfinite(reflectance):
                    data.append([wavelength, reflectance])

            except ValueError:
                continue

    data = np.array(data)
    data = data[np.argsort(data[:, 0])]

    data = data[
        (data[:, 0] >= 1000) &
        (data[:, 0] <= 4300)
    ]

    wavelength = data[:, 0]
    reflectance = data[:, 1]

    wavelength_steps = np.diff(wavelength)
    slopes = np.diff(reflectance) / wavelength_steps

    largest_indices = np.argsort(np.abs(slopes))[-5:][::-1]

    print("\n" + "=" * 55)
    print(mineral)
    print("=" * 55)

    print(f"Number of samples: {len(data)}")
    print(f"Median wavelength spacing: {np.median(wavelength_steps):.4f} nm")
    print(f"Minimum wavelength spacing: {np.min(wavelength_steps):.4f} nm")
    print(f"Maximum wavelength spacing: {np.max(wavelength_steps):.4f} nm")

    print("\nFive largest absolute spectral slopes:")

    for i in largest_indices:
        print(
            f"{wavelength[i]:.2f}–{wavelength[i+1]:.2f} nm | "
            f"Slope: {slopes[i]:.6f} reflectance/nm"
        )
