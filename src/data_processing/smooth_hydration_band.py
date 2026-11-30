
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

filepath = r"C:\Users\ffgon\Downloads\20190307T172835S205_ovr_scil3c_calv2.fits"

with fits.open(filepath) as hdul:
    spectrum = hdul[0].data.flatten()
    wavelengths = hdul[1].data.flatten()

# Select hydration feature
mask = (wavelengths >= 2.60) & (wavelengths <= 3.20)

x = wavelengths[mask]
y = spectrum[mask]

# Define linear continuum
left_index = 0
right_index = len(x) - 1

continuum = np.linspace(
    y[left_index],
    y[right_index],
    len(y)
)

# Compare different smoothing window sizes
windows = [7, 11, 15, 21]

print("\n===== SMOOTHED HYDRATION BAND ANALYSIS =====")

plt.figure(figsize=(12, 6))
plt.plot(x, y, alpha=0.4, label="Original spectrum")

for window in windows:

    smoothed = savgol_filter(
        y,
        window_length=window,
        polyorder=2
    )

    continuum_removed = smoothed / continuum

    minimum_index = np.argmin(continuum_removed)

    center = x[minimum_index]
    minimum = continuum_removed[minimum_index]
    depth = (1 - minimum) * 100

    print(f"\nSmoothing window: {window} channels")
    print("Band centre:", center, "micrometers")
    print("Band depth:", depth, "%")

    plt.plot(
        x,
        smoothed,
        label=f"Smoothed: {window} channels"
    )

plt.xlabel("Wavelength (micrometers)")
plt.ylabel("I/F")
plt.title("Comparison of Hydration Band Smoothing")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/figures/hydration_band_smoothing.png",
    dpi=300
)

plt.show()
