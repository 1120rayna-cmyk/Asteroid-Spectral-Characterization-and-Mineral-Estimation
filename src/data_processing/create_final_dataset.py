
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

# =====================================================
# 1. PATHS AND CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

MINERAL_FOLDER = ROOT / "data/raw/mineral_reference/selected"

FITS_FILE = (
    ROOT / "data/raw/ovirs_detailed_survey/"
    "20190307T172835S205_ovr_scil3c_calv2.fits"
)

OUTPUT = ROOT / "data/processed"
FIGURES = ROOT / "results/data_processing"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MINERAL_FILES = {
    "calcite": "calcite.tab.txt",
    "magnetite": "magnetite.tab.txt",
    "olivine": "olivine.tab.txt",
    "serpentine": "serpentine.tab",
}

MINERALS = list(MINERAL_FILES.keys())

ANALYSIS_MIN = 1.8
ANALYSIS_MAX = 4.0


# =====================================================
# 2. LOAD BENNU SCIL3C
# =====================================================

if not FITS_FILE.exists():
    raise FileNotFoundError(f"Bennu FITS file not found: {FITS_FILE}")

with fits.open(FITS_FILE) as hdul:
    bennu = np.asarray(hdul[0].data[0], dtype=float)
    bennu_wavelength = np.asarray(hdul[1].data, dtype=float)
    header = hdul[0].header

if len(bennu) != len(bennu_wavelength):
    raise ValueError("Bennu wavelength and spectrum lengths differ.")

bennu_valid = (
    np.isfinite(bennu)
    & np.isfinite(bennu_wavelength)
    & (bennu_wavelength < ANALYSIS_MAX)
)

print("Bennu channels:", len(bennu))
print("Valid Bennu channels:", np.sum(bennu_valid))


# =====================================================
# 3. LOAD AND VALIDATE MINERAL REFERENCES
# =====================================================

mineral_data = {}

for mineral, filename in MINERAL_FILES.items():

    file_path = MINERAL_FOLDER / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing mineral file: {file_path}"
        )

    rows = []

    with open(file_path, "r", errors="ignore") as f:

        next(f, None)

        for line in f:
            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                wavelength_nm = float(parts[0])
                reflectance = float(parts[1])
            except ValueError:
                continue

            if (
                np.isfinite(wavelength_nm)
                and np.isfinite(reflectance)
            ):
                rows.append([
                    wavelength_nm / 1000.0,
                    reflectance
                ])

    data = np.asarray(rows, dtype=float)

    if data.ndim != 2 or len(data) < 2:
        raise ValueError(
            f"Insufficient valid samples: {mineral}"
        )

    original_order_increasing = np.all(
        np.diff(data[:, 0]) > 0
    )

    data = data[np.argsort(data[:, 0])]

    _, unique_indices = np.unique(
        data[:, 0],
        return_index=True
    )
    data = data[np.sort(unique_indices)]

    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(
            f"Wavelength ordering problem remains: {mineral}"
        )

    if np.any(~np.isfinite(data)):
        raise ValueError(
            f"Non-finite values found: {mineral}"
        )

    mineral_data[mineral] = data

    print(
        f"{mineral}: {len(data)} samples | "
        f"{data[0, 0]:.4f}-{data[-1, 0]:.4f} µm | "
        f"originally increasing: {original_order_increasing}"
    )


# =====================================================
# 4. DETERMINE COMMON MEASURED OVERLAP
# =====================================================

common_min = max(
    ANALYSIS_MIN,
    max(data[:, 0].min() for data in mineral_data.values())
)

common_max = min(
    ANALYSIS_MAX,
    min(data[:, 0].max() for data in mineral_data.values())
)

if common_min >= common_max:
    raise ValueError(
        "Minerals have no common wavelength overlap."
    )

print(
    f"\nFour-mineral overlap: "
    f"{common_min:.4f}-{common_max:.4f} µm"
)

common_mask = (
    bennu_valid
    & (bennu_wavelength >= common_min)
    & (bennu_wavelength <= common_max)
)

common_wavelength = bennu_wavelength[common_mask]
common_bennu = bennu[common_mask]

if len(common_wavelength) < 2:
    raise ValueError(
        "Insufficient Bennu channels in common mineral range."
    )

common_valid_mask = np.isfinite(common_bennu)

if not np.all(common_valid_mask):
    raise ValueError(
        "Non-finite values found in common Bennu spectrum."
    )


# =====================================================
# 5. INTERPOLATE MINERAL ENDMEMBERS
# =====================================================

endmember_columns = []

for mineral in MINERALS:

    data = mineral_data[mineral]

    interpolated = np.interp(
        common_wavelength,
        data[:, 0],
        data[:, 1]
    )

    endmember_columns.append(interpolated)

endmember_matrix = np.column_stack(endmember_columns)

if endmember_matrix.shape != (
    len(common_wavelength),
    len(MINERALS)
):
    raise ValueError("Unexpected endmember matrix dimensions.")

if not np.all(np.isfinite(endmember_matrix)):
    raise ValueError("Non-finite endmember values detected.")


# =====================================================
# 6. SAVE PROCESSED DATA
# =====================================================

np.save(OUTPUT / "common_wavelengths.npy", common_wavelength)
np.save(OUTPUT / "common_bennu_spectrum.npy", common_bennu)
np.save(OUTPUT / "mineral_endmembers.npy", endmember_matrix)

np.save(OUTPUT / "bennu_wavelengths.npy", bennu_wavelength)
np.save(OUTPUT / "bennu_spectrum.npy", bennu)

np.save(
    OUTPUT / "valid_wavelength_mask.npy",
    bennu_valid
)

np.save(
    OUTPUT / "common_valid_wavelength_mask.npy",
    common_valid_mask
)

for mineral in MINERALS:
    np.save(
        OUTPUT / f"{mineral}_processed.npy",
        mineral_data[mineral]
    )


# =====================================================
# 7. METADATA FOR TEAM HANDOFF
# =====================================================

metadata = {
    "target": "Bennu",
    "instrument": "OSIRIS-REx OVIRS",
    "bennu_product": "SCIL3C",

    "wavelength_unit": "micrometers",
    "bennu_spectrum_unit": "I/F",
    "mineral_reference_unit": "reflectance",

    "minerals_column_order": MINERALS,

    "common_measured_range_um": [
        float(common_min),
        float(common_max)
    ],

    "common_channel_count": int(len(common_wavelength)),

    "original_bennu_channel_count": int(len(bennu)),
    "original_valid_mask_shape": list(bennu_valid.shape),
    "common_valid_mask_shape": list(common_valid_mask.shape),

    "analysis_cutoff_um": ANALYSIS_MAX,

    "bennu_mask_rule": (
        "Finite Bennu values with wavelength below 4.0 micrometers"
    ),

    "common_mask_file": "common_valid_wavelength_mask.npy",
    "original_mask_file": "valid_wavelength_mask.npy",

    "interpolation": "Linear interpolation",
    "extrapolation": False,

    "mineral_sources": MINERAL_FILES,

    # Laboratory measurement geometry for all four minerals.
    "mineral_measurement_geometries": {
        "calcite": {
            "geometry": "Biconical",
            "instrument": (
                "Nicolet 740 FTIR with Spectra-Tech "
                "Bi-conical Diffuse Reflectance Accessory"
            ),
            "measurement_date": "1997-08-08"
        },

        "magnetite": {
            "geometry": "Biconical",
            "instrument": (
                "Nicolet 740 FTIR with Spectra-Tech "
                "Bi-conical Diffuse Reflectance Accessory"
            ),
            "measurement_date": "1992-10-26"
        },

        "olivine": {
            "geometry": "Biconical",
            "instrument": (
                "Thermo Nicolet Nexus 870 FTIR with "
                "Pike AutoDiff Diffuse Reflectance Accessory"
            ),
            "measurement_date": "2008-03-06"
        },

        "serpentine": {
            "geometry": "Biconical",
            "instrument": (
                "Nicolet 740 FTIR with Spectra-Tech "
                "Bi-conical Diffuse Reflectance Accessory"
            ),
            "measurement_date": "2001-11-30"
        }
    },

    # Bennu observation geometry.
    "bennu_observation_geometry": {
        "incidence_angle_deg": 77.16046,
        "emission_angle_deg": 74.17889,
        "phase_angle_deg": 7.51462,
        "observation_date": "2019-03-07",

        "photometric_correction_applied": False,

        "correction_status": (
            "No photometric correction applied. The available "
            "published OVIRS McEwen model selection excluded "
            "observations with incidence or emission angles above "
            "70 degrees. This observation exceeds both thresholds."
        ),

        "interpretation": (
            "Bennu I/F and laboratory reflectance are both "
            "dimensionless but are not automatically comparable "
            "because their illumination and viewing geometries "
            "differ. Quantitative mineral abundances are not "
            "validated by the current uncorrected comparison."
        )
    },

    "photometric_comparison": {
        "published_reference": (
            "Zou et al. (2021), Photometry of asteroid "
            "(101955) Bennu with OVIRS on OSIRIS-REx, "
            "Icarus 358, 114183."
        ),

        "published_model_wavelength_range_um": [0.4, 3.7],
        "recommended_sensitivity_range_um": [1.8, 3.7],
        "current_dataset_range_um": [1.8, 4.0],

        "normalization_applied": False,

        "reason": (
            "No arbitrary scaling or unvalidated photometric "
            "correction was applied. The published model's "
            "geometry-selection criteria are not satisfied by "
            "this Bennu observation."
        ),

        "nnls_interpretation": (
            "Treat current NNLS coefficients as exploratory "
            "relative fitting coefficients, not validated "
            "mineral abundances."
        )
    },

    # Serpentine reference and splice investigation.
    "serpentine_notes": {
        "sample": "Lizardite C53",
        "sample_id": "JB-JLB-526",
        "relab_spectrum_id": "1101s526",

        "measurement_geometry": "Biconical",

        "instrument": (
            "Nicolet 740 FTIR with Spectra-Tech "
            "Bi-conical Diffuse Reflectance Accessory"
        ),

        "measurement_date": "2001-11-30",
        "original_samples": 2580,

        "original_wavelength_range_nm": [
            850.2,
            25920.7
        ],

        "reported_splice_nm": 3100,

        "observed_issue": (
            "Local visual inspection showed no obvious abrupt "
            "reflectance step. Residual analysis indicates "
            "modestly elevated variability in the 3100-3300 nm "
            "interval relative to adjacent comparison intervals."
        ),

        "splice_noise_assessment": {
            "method": (
                "Savitzky-Golay smoothing with window length 21 "
                "and polynomial order 2; robust residual scale "
                "estimated as 1.4826 times the median absolute "
                "deviation from the residual median."
            ),

            "intervals_nm": {
                "2900-3100": {
                    "channels": 29,
                    "robust_sigma": 0.00037254
                },

                "3100-3300": {
                    "channels": 102,
                    "robust_sigma": 0.00041062
                },

                "3300-4000": {
                    "channels": 274,
                    "robust_sigma": 0.00034832
                }
            },

            "decision": (
                "Flag 3100-3300 nm for sensitivity analysis. "
                "Do not automatically exclude these channels "
                "from the primary dataset."
            ),

            "limitations": (
                "Residual estimates are exploratory and depend "
                "on smoothing and wavelength sampling. They do "
                "not establish that every channel in the interval "
                "is unreliable."
            )
        },

        "processing": (
            "Wavelength-reflectance pairs sorted together; "
            "original reference file preserved. No smoothing "
            "or splice correction applied to the endmember."
        )
    },

    # Scientific limitations and interpretation.
    "scientific_cautions": [
        (
            "Bennu I/F and laboratory reflectance are geometry-"
            "dependent measurements. Direct quantitative "
            "comparison requires appropriate photometric treatment."
        ),

        (
            "The selected Bennu observation has incidence and "
            "emission angles above the 70-degree selection "
            "threshold used in the published OVIRS photometric "
            "model dataset."
        ),

        (
            "No arbitrary normalization or unvalidated "
            "photometric correction has been applied."
        ),

        (
            "The current 4.0 micrometer cutoff is a conservative "
            "data-processing choice, not proof that all channels "
            "below it are free of measurement effects."
        ),

        (
            "The published OVIRS photometric study used data "
            "through 3.7 micrometers. Results above this range "
            "require additional caution."
        ),

        (
            "The serpentine 3100-3300 nm interval has modestly "
            "elevated residual variability and should be "
            "evaluated through sensitivity analysis."
        ),

        (
            "All four laboratory endmembers are classified as "
            "biconical diffuse-reflectance measurements. This "
            "classification alone does not establish angular "
            "photometric equivalence with OVIRS."
        ),

        (
            "Olivine was measured using a different FTIR instrument "
            "and diffuse-reflectance accessory from the other "
            "three mineral references."
        )
    ]
}

with open(
    OUTPUT / "spectral_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)


# =====================================================
# 8. QUALITY-CONTROL PLOTS
# =====================================================

plt.figure(figsize=(11, 5))
plt.plot(bennu_wavelength, bennu, linewidth=0.8)

plt.axvline(
    ANALYSIS_MAX,
    linestyle="--",
    label="4.0 µm analysis cutoff"
)

plt.axhline(0, linestyle=":", linewidth=0.8)
plt.xlabel("Wavelength (µm)")
plt.ylabel("Bennu I/F")
plt.title("Bennu SCIL3C Spectrum")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "bennu_cleaned_spectrum.png",
    dpi=300
)
plt.close()


plt.figure(figsize=(11, 6))

for mineral in MINERALS:
    data = mineral_data[mineral]
    plt.plot(data[:, 0], data[:, 1], label=mineral)

plt.axvspan(
    common_min,
    common_max,
    alpha=0.15,
    label="Common analysis range"
)

plt.xlabel("Wavelength (µm)")
plt.ylabel("Reflectance")
plt.title("Four Mineral Reference Spectra")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "mineral_reference_comparison.png",
    dpi=300
)
plt.close()


plt.figure(figsize=(11, 6))

for i, mineral in enumerate(MINERALS):
    plt.plot(
        common_wavelength,
        endmember_matrix[:, i],
        label=mineral
    )

plt.xlabel("Wavelength (µm)")
plt.ylabel("Interpolated reflectance")
plt.title("Aligned Four-Mineral Endmember Matrix")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "aligned_endmembers.png",
    dpi=300
)
plt.close()


plt.figure(figsize=(11, 3))
plt.plot(bennu_wavelength, bennu_valid.astype(int))

plt.xlabel("Wavelength (µm)")
plt.ylabel("Valid channel")
plt.title("Bennu Original-Grid Validity Mask")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "wavelength_coverage.png",
    dpi=300
)
plt.close()


# =====================================================
# 9. FINAL VALIDATION
# =====================================================

assert bennu_valid.shape == bennu.shape
assert common_valid_mask.shape == common_bennu.shape
assert common_wavelength.shape == common_bennu.shape

assert endmember_matrix.shape == (
    len(common_wavelength),
    len(MINERALS)
)

assert MINERALS == [
    "calcite",
    "magnetite",
    "olivine",
    "serpentine"
]

assert np.all(common_valid_mask)
assert np.all(np.isfinite(common_wavelength))
assert np.all(np.isfinite(common_bennu))
assert np.all(np.isfinite(endmember_matrix))
assert np.all(np.diff(common_wavelength) > 0)

assert metadata["minerals_column_order"] == MINERALS

assert all(
    metadata["mineral_measurement_geometries"][mineral]["geometry"]
    == "Biconical"
    for mineral in MINERALS
)

assert metadata["bennu_observation_geometry"][
    "photometric_correction_applied"
] is False

# Verify that the saved metadata can be read back.
with open(
    OUTPUT / "spectral_metadata.json",
    "r",
    encoding="utf-8"
) as f:
    saved_metadata = json.load(f)

assert saved_metadata["minerals_column_order"] == MINERALS
assert len(saved_metadata["mineral_measurement_geometries"]) == 4


# =====================================================
# 10. FINAL REPORT
# =====================================================

print("\n========== DATASET CREATED ==========")

print("Common wavelength range:", common_min, "to", common_max, "µm")
print("Common channels:", len(common_wavelength))
print("Endmember matrix shape:", endmember_matrix.shape)
print("Mineral column order:", MINERALS)

print("Original Bennu spectrum shape:", bennu.shape)
print("Original validity mask shape:", bennu_valid.shape)
print("Common Bennu spectrum shape:", common_bennu.shape)
print("Common validity mask shape:", common_valid_mask.shape)

print("Valid Bennu channels:", np.sum(bennu_valid))
print("Excluded Bennu channels:", np.sum(~bennu_valid))

print("Laboratory geometries verified:", len(MINERALS))
print("Photometric correction applied: False")
print("Metadata JSON validation: PASSED")

print("\nSaved processed files in:", OUTPUT)
print("Saved QC plots in:", FIGURES)

print("\nDATASET PREPARATION COMPLETE")
