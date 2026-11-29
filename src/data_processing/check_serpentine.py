import numpy as np
import os

file_path = os.path.join(
    "data",
    "raw",
    "mineral_reference",
    "selected",
    "splib07a_Serpentine_HS8.3B_NIC4cbc_RREF.txt"
)

wavelengths = []
reflectances = []

with open(file_path, "r", errors="ignore") as f:
    for line in f:
        values = line.split()

        if len(values) >= 2:
            try:
                w = float(values[0])
                r = float(values[1])

                wavelengths.append(w)
                reflectances.append(r)
            except ValueError:
                continue

print("Number of samples:", len(wavelengths))

if wavelengths:
    print("Minimum wavelength:", min(wavelengths))
    print("Maximum wavelength:", max(wavelengths))