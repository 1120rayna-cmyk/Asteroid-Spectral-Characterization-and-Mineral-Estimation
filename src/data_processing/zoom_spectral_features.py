
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data/raw/mineral_reference/selected")

minerals = {
    "Calcite": {
        "file": "calcite.tab.txt",
        "ranges": [(3280, 3400), (3950, 4100)]
    },
    "Magnetite": {
        "file": "magnetite.tab.txt",
        "ranges": [(2550, 2800)]
    },
    "Olivine": {
        "file": "olivine.tab.txt",
        "ranges": [(1350, 1410), (2630, 2720)]
    },
    "Serpentine": {
        "file": "serpentine.tab.txt",
        "ranges": [(1350, 1410), (2630, 2730)]
    }
}

fig, axes = plt.subplots(4, 2, figsize=(14, 15))

for row, (mineral, info) in enumerate(minerals.items()):

    data = []

    with open(DATA_DIR / info["file"], "r",
              encoding="utf-8", errors="ignore") as file:

        for line in file:
            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wl = float(parts[0])
                ref = float(parts[1])

                if np.isfinite(wl) and np.isfinite(ref):
                    data.append([wl, ref])

            except ValueError:
                continue

    data = np.array(data)
    data = data[np.argsort(data[:, 0])]

    for col in range(2):
        ax = axes[row, col]

        if col >= len(info["ranges"]):
            ax.set_visible(False)
            continue

        low, high = info["ranges"][col]

        selected = data[
            (data[:, 0] >= low) &
            (data[:, 0] <= high)
        ]

        ax.plot(selected[:, 0], selected[:, 1], linewidth=1)
        ax.set_title(f"{mineral}: {low}-{high} nm")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance")
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("mineral_spectral_feature_zoom.png", dpi=300)
plt.show()
