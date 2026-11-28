from astropy.io import fits
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

fits_file = (
    project_root / "data" / "raw"
    / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

with fits.open(fits_file) as hdul:

    print("===== FITS STRUCTURE =====")
    hdul.info()

    for i, hdu in enumerate(hdul):
        print(f"\n===== HDU {i} HEADER =====")
        print(hdu.header)
with fits.open(fits_file) as hdul:
    for i, hdu in enumerate(hdul):
        print(f"\nHDU {i} keywords:")

        for key in hdu.header:
            if any(word in key.upper() for word in
                   ["ERR", "UNC", "SIGMA", "QUALITY", "FLAG"]):
                print(key, "=", hdu.header[key])