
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

    # Restrict to our common wavelength range
    data = data[
        (data[:, 0] >= 1000) &
        (data[:, 0] <= 4300)
    ]

    wavelengths = data[:, 0]
    reflectance = data[:, 1]

    changes = np.abs(np.diff(reflectance))

    # Find the 8 largest consecutive reflectance changes
    largest_indices = np.argsort(changes)[-8:][::-1]

    print("\n" + "=" * 55)
    print(mineral)
    print("=" * 55)

    for i in largest_indices:
        print(
            f"Wavelength: {wavelengths[i]:.2f} -> "
            f"{wavelengths[i+1]:.2f} nm | "
            f"Reflectance: {reflectance[i]:.5f} -> "
            f"{reflectance[i+1]:.5f} | "
            f"Change: {changes[i]:.5f}"
        )
