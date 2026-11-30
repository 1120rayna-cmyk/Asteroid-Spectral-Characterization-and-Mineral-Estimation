from astropy.io import fits
import numpy as np
import os

file_path = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "20190307T172835S205_ovr_scil3a_calv2.fits"
)

with fits.open(file_path) as hdul:
    data = hdul[0].data
    wavelengths = hdul[1].data

    radiance = data[0, 0, :]
    uncertainty = data[0, 1, :]
    quality = data[0, 2, :]

    print("===== SCIL3A PLANE ANALYSIS =====")

    for name, values in [
        ("RADIANCE", radiance),
        ("UNCERTAINTY", uncertainty),
        ("QUALITY FLAGS", quality)
    ]:
        print(f"\n{name}")
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("Mean:", np.mean(values))
        print("NaN values:", np.isnan(values).sum())

    print("\n===== QUALITY FLAG COUNTS =====")
    flags, counts = np.unique(quality, return_counts=True)

    for flag, count in zip(flags, counts):
        print(f"Flag {flag}: {count} channels")

    print("\n===== SAMPLE VALUES =====")
    for i in [0, 100, 500, 1000, 1200, 1392]:
        print(
            f"{wavelengths[i]:.3f} um | "
            f"Radiance: {radiance[i]:.8e} | "
            f"Uncertainty: {uncertainty[i]:.8e} | "
            f"Quality: {quality[i]}"
        )
relative_uncertainty = (
    uncertainty / np.abs(radiance)
) * 100

print("\n===== RELATIVE UNCERTAINTY BY REGION =====")

regions = [
    (2.60, 3.20),
    (3.50, 4.00),
    (4.00, 4.34)
]

for low, high in regions:
    mask = (wavelengths >= low) & (wavelengths <= high)

    values = relative_uncertainty[mask]

    print(f"\n{low:.2f}–{high:.2f} µm")
    print("Mean:", np.mean(values), "%")
    print("Median:", np.median(values), "%")
    print("Maximum:", np.max(values), "%")
# Signal-to-noise ratio
snr = np.abs(radiance) / uncertainty

print("\n===== SIGNAL-TO-NOISE RATIO =====")

regions = [
    (0.40, 1.00),
    (1.00, 2.00),
    (2.00, 2.60),
    (2.60, 3.20),
    (3.20, 3.50),
    (3.50, 4.00),
    (4.00, 4.34)
]

for low, high in regions:
    mask = (wavelengths >= low) & (wavelengths <= high)
    values = snr[mask]

    print(f"\n{low:.2f}–{high:.2f} µm")
    print("Mean SNR:", np.mean(values))
    print("Median SNR:", np.median(values))
    print("Minimum SNR:", np.min(values))
    print("Maximum SNR:", np.max(values))