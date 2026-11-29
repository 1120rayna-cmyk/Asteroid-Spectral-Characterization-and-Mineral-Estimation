
import os
import numpy as np
import matplotlib.pyplot as plt
print("RUNNING UPDATED PLOTTING SCRIPT")
# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "mineral_reference",
    "selected"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# 2. MINERAL FILES
# ==================================================

minerals = {
    "Calcite": "calcite.tab.txt",
    "Magnetite": "magnetite.tab.txt",
    "Olivine": "olivine.tab.txt",
    "Serpentine": "serpentine.tab.txt"
}

spectra = {}


# ==================================================
# 3. LOAD AND PREPARE SPECTRAL DATA
# ==================================================

print("\nLOADING MINERAL SPECTRA")
print("=" * 50)

for mineral, filename in minerals.items():

    filepath = os.path.join(DATA_DIR, filename)

    numerical_rows = []

    with open(
        filepath,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wavelength = float(parts[0])
                reflectance = float(parts[1])

                numerical_rows.append(
                    [wavelength, reflectance]
                )

            except ValueError:
                continue

    if not numerical_rows:
        raise ValueError(
            f"No numerical data found for {mineral}"
        )

    data = np.array(numerical_rows)

    wavelengths = data[:, 0]
    reflectance = data[:, 1]

    # Sort wavelengths in increasing order
    order = np.argsort(wavelengths)

    wavelengths = wavelengths[order]
    reflectance = reflectance[order]

    spectra[mineral] = (
        wavelengths,
        reflectance
    )

    print(
        f"{mineral}: loaded {len(wavelengths)} samples | "
        f"{wavelengths.min():.1f} - "
        f"{wavelengths.max():.1f} nm"
    )


# ==================================================
# 4. PLOT 1: FULL-RANGE INDIVIDUAL SPECTRA
# ==================================================

fig1, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

for ax, (mineral, values) in zip(
    axes.flatten(),
    spectra.items()
):

    wavelengths, reflectance = values

    ax.plot(wavelengths, reflectance)

    ax.set_title(
        f"{mineral} - Full Available Spectrum"
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")

    ax.grid(True, alpha=0.3)

fig1.suptitle(
    "Full-Range Mineral Spectral Comparison",
    fontsize=15
)

fig1.tight_layout()

full_range_path = os.path.join(
    OUTPUT_DIR,
    "mineral_spectra_full_range.png"
)

fig1.savefig(
    full_range_path,
    dpi=300,
    bbox_inches="tight"
)


# ==================================================
# 5. PLOT 2: 1800-4300 NM SPECTRAL SUBSET
# ==================================================

SUBSET_MIN = 1800
SUBSET_MAX = 4300

fig2, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

for ax, (mineral, values) in zip(
    axes.flatten(),
    spectra.items()
):

    wavelengths, reflectance = values

    mask = (
        (wavelengths >= SUBSET_MIN) &
        (wavelengths <= SUBSET_MAX)
    )

    ax.plot(
        wavelengths[mask],
        reflectance[mask]
    )

    ax.set_xlim(
        SUBSET_MIN,
        SUBSET_MAX
    )

    ax.set_title(
        f"{mineral} - {SUBSET_MIN}-{SUBSET_MAX} nm"
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")

    ax.grid(True, alpha=0.3)

fig2.suptitle(
    "Mineral Spectra: 1800-4300 nm Subset",
    fontsize=15
)

fig2.tight_layout()

subset_path = os.path.join(
    OUTPUT_DIR,
    "mineral_spectra_1800_4300.png"
)

fig2.savefig(
    subset_path,
    dpi=300,
    bbox_inches="tight"
)


# ==================================================
# 6. PLOT 3: OVIRS WAVELENGTH RANGE
# ==================================================

OVIRS_MIN = 400
OVIRS_MAX = 4300

fig3, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

for ax, (mineral, values) in zip(
    axes.flatten(),
    spectra.items()
):

    wavelengths, reflectance = values

    mask = (
        (wavelengths >= OVIRS_MIN) &
        (wavelengths <= OVIRS_MAX)
    )

    ax.plot(
        wavelengths[mask],
        reflectance[mask]
    )

    ax.set_xlim(
        OVIRS_MIN,
        OVIRS_MAX
    )

    ax.set_title(
        f"{mineral} - OVIRS Range"
    )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")

    ax.grid(True, alpha=0.3)

fig3.suptitle(
    "Mineral Spectra Within Approximate OVIRS Range",
    fontsize=15
)

fig3.tight_layout()

ovirs_path = os.path.join(
    OUTPUT_DIR,
    "mineral_spectra_ovirs_range.png"
)

fig3.savefig(
    ovirs_path,
    dpi=300,
    bbox_inches="tight"
)


# ==================================================
# 7. SAVE CONFIRMATION
# ==================================================

print("\n" + "=" * 50)
print("ALL THREE PLOTS SAVED SUCCESSFULLY")
print("=" * 50)

print("\n1. Full-range spectra:")
print(full_range_path)

print("\n2. 1800-4300 nm subset:")
print(subset_path)

print("\n3. OVIRS-range spectra:")
print(ovirs_path)


# Display all three figures after saving
plt.show()
