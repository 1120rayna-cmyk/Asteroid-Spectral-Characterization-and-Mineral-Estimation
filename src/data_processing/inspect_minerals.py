
from pathlib import Path
import numpy as np

folder = Path("data/raw/mineral_reference/selected")

files = sorted(folder.glob("*.tab.txt"))

print("\nMINERAL SPECTRAL VALIDATION")
print("=" * 65)

for file in files:

    print(f"\nMINERAL: {file.name}")
    print("-" * 45)

    # Read only valid numerical rows
    rows = []

    with open(file, "r", errors="ignore") as f:
        next(f)  # Skip sample count

        for line in f:
            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0])
                reflectance = float(parts[1])
                rows.append([wavelength, reflectance])
            except ValueError:
                continue

    data = np.array(rows, dtype=float)

    wavelength = data[:, 0]
    reflectance = data[:, 1]

    print("Number of numerical samples:", len(data))
    print("Wavelength range:",
          wavelength.min(), "to", wavelength.max(), "nm")
    print("Reflectance range:",
          reflectance.min(), "to", reflectance.max())
    print("Average reflectance:", np.mean(reflectance))
    print("Wavelengths increasing:",
          np.all(np.diff(wavelength) > 0))
    print("Invalid numerical values:",
          not np.all(np.isfinite(data)))

print("\nVALIDATION COMPLETE")

from pathlib import Path
import numpy as np

file = Path("data/raw/mineral_reference/selected/serpentine.tab.txt")

rows = []

with open(file, "r", errors="ignore") as f:
    next(f)

    for line in f:
        parts = line.split()

        if len(parts) >= 2:
            try:
                rows.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue

data = np.array(rows)

wavelength = data[:, 0]
reflectance = data[:, 1]

differences = np.diff(wavelength)

problem_indices = np.where(differences <= 0)[0]

print("\nSERPENTINE WAVELENGTH INVESTIGATION")
print("=" * 55)

print("Number of problematic intervals:", len(problem_indices))

for i in problem_indices[:20]:
    print(f"\nIndex: {i}")
    print("Previous:", wavelength[i], reflectance[i])
    print("Current: ", wavelength[i+1], reflectance[i+1])
    print("Difference:", differences[i])

print("\nTotal duplicate wavelengths:",
      len(wavelength) - len(np.unique(wavelength)))
