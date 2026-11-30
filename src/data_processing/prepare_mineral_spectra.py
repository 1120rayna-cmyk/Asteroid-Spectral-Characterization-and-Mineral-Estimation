
from pathlib import Path
import numpy as np

folder = Path("data/raw/mineral_reference/selected")

minerals = [
    "calcite",
    "magnetite",
    "olivine",
    "serpentine"
]

prepared_spectra = {}

for mineral in minerals:

    file = folder / f"{mineral}.tab.txt"

    data = []

    with open(file, "r", errors="ignore") as f:
        next(f)

        for line in f:
            parts = line.split()

            if len(parts) >= 2:
                try:
                    data.append([
                        float(parts[0]),
                        float(parts[1])
                    ])
                except ValueError:
                    continue

    data = np.array(data, dtype=float)

    # Sort by wavelength, keeping reflectance paired
    data = data[np.argsort(data[:, 0])]

    wavelength = data[:, 0]
    reflectance = data[:, 1]

    prepared_spectra[mineral] = data

    print(f"\n{mineral.upper()}")
    print("Samples:", len(data))
    print("Wavelength range:",
          wavelength.min(), "to", wavelength.max())
    print("Strictly increasing:",
          np.all(np.diff(wavelength) > 0))

print("\nAll four spectra prepared in memory.")
