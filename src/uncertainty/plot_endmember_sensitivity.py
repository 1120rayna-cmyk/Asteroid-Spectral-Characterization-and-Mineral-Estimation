
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "uncertainty"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(
    RESULTS / "actual_bennu_endmember_sensitivity_summary.csv"
)

minerals = ["calcite", "magnetite", "serpentine"]

for wavelength_range in ["1.8-4.0", "1.8-3.7"]:

    subset = summary[
        summary["wavelength_range"] == wavelength_range
    ]

    plt.figure(figsize=(9, 6))

    for mineral in minerals:
        mineral_data = subset[
            subset["mineral"] == mineral
        ].sort_values("perturbation_level")

        plt.plot(
            mineral_data["perturbation_level"] * 100,
            mineral_data["coefficient_std"],
            marker="o",
            label=mineral.capitalize()
        )

    plt.xlabel("Assumed endmember perturbation (%)")
    plt.ylabel("Coefficient standard deviation")
    plt.title(
        f"Endmember Sensitivity ({wavelength_range} µm)"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    filename = (
        f"endmember_coefficient_variability_"
        f"{wavelength_range.replace('.', '_')}.png"
    )

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Saved:", FIGURES / filename)

print("\nEndmember sensitivity figures generated.")
