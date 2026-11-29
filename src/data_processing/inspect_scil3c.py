from astropy.io import fits
import os

file_path = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "20190307T172835S205_ovr_scil3a_calv2.fits"
)

with fits.open(file_path) as hdul:
    print("\n===== SCIL3A FITS STRUCTURE =====")
    hdul.info()

    for i, hdu in enumerate(hdul):
        print(f"\n--- HDU {i} ---")
        print("Type:", type(hdu).__name__)
        print("Shape:", getattr(hdu.data, "shape", None))
        print("Header:")
        print(repr(hdu.header))
