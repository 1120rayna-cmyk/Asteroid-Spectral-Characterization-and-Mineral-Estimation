
import os
import numpy as np

filepath = os.path.join(
    "data",
    "raw",
    "mineral_reference",
    "selected",
    "serpentine.tab.txt"
)

rows = []

with open(filepath, "r", encoding="utf-8", errors="ignore") as file:
    for line in file:
        parts = line.split()

        if len(parts) < 3:
            continue

        try:
            rows.append([
                float(parts[0]),
                float(parts[1]),
                float(parts[2])
            ])
        except ValueError:
            continue

data = np.array(rows)

wavelength = data[:, 0]
reflectance = data[:, 1]
std_dev = data[:, 2]
print("\nUNCERTAINTY BY WAVELENGTH REGION")
print("=" * 50)

regions = [
    (400, 470),
    (470, 880),
    (880, 1050)
]

for start, end in regions:
    mask = (wavelength >= start) & (wavelength < end)

    values = std_dev[mask]

    print(f"\n{start}-{end} nm")
    print("Samples:", len(values))
    print("Mean SD:", round(np.mean(values), 6))
    print("Minimum SD:", round(np.min(values), 6))
    print("Maximum SD:", round(np.max(values), 6))

print("SERPENTINE UNCERTAINTY VALIDATION")
print("=" * 45)

print("Measurements:", len(data))
print("Standard deviation minimum:", np.min(std_dev))
print("Standard deviation maximum:", np.max(std_dev))
print("Standard deviation mean:", np.mean(std_dev))
print("Negative values:", np.sum(std_dev < 0))
print("Zero values:", np.sum(std_dev == 0))
print("Non-finite values:", np.sum(~np.isfinite(std_dev)))

print("\nFirst 10 standard deviation values:")
print(std_dev[:10])

import matplotlib.pyplot as plt

plt.figure(figsize=(11, 5))

plt.plot(
    wavelength,
    std_dev,
    linewidth=1.5,
    label="Serpentine Standard Deviation"
)

plt.xlabel("Wavelength (nm)")
plt.ylabel("Standard Deviation")
plt.title("Serpentine Measurement Uncertainty")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

output_path = os.path.join(
    "outputs",
    "figures",
    "serpentine_uncertainty.png"
)

plt.savefig(output_path, dpi=300)
plt.close()

print("\nUncertainty plot saved:", output_path)

# Reflectance with measurement uncertainty envelope

plt.figure(figsize=(12, 6))

plt.plot(
    wavelength,
    reflectance,
    label="Serpentine Reflectance"
)

plt.fill_between(
    wavelength,
    reflectance - std_dev,
    reflectance + std_dev,
    alpha=0.25,
    label="±1 Standard Deviation"
)

plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance")
plt.title("Serpentine Reflectance with Measurement Uncertainty")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

output_path = os.path.join(
    "outputs",
    "figures",
    "serpentine_reflectance_uncertainty.png"
)

plt.savefig(output_path, dpi=300)
plt.show()

print("Saved:", output_path)
print("\nUNCERTAINTY BY WAVELENGTH REGION")
print("=" * 50)

regions = [
    (400, 470),
    (470, 880),
    (880, 1050)
]

for start, end in regions:
    mask = (wavelength >= start) & (wavelength < end)

    values = std_dev[mask]

    print(f"\n{start}-{end} nm")
    print("Samples:", len(values))
    print("Mean SD:", np.mean(values))
    print("Minimum SD:", np.min(values))
    print("Maximum SD:", np.max(values))