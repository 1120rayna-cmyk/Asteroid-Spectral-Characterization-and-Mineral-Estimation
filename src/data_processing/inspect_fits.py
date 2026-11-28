from astropy.io import fits
from pathlib import Path

# Locate the NASA FITS file
project_root = Path(__file__).resolve().parents[2]

fits_file = (
    project_root
    / "data"
    / "raw"
    / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

# Check that the file exists
if not fits_file.exists():
    raise FileNotFoundError(f"FITS file not found: {fits_file}")

# Open and inspect the FITS file
with fits.open(fits_file) as hdul:

    print("NASA OVIRS FITS FILE")
    print("=" * 45)

    hdul.info()

    print("\nDetailed HDU information:")

    for i, hdu in enumerate(hdul):
        print(f"\nHDU {i}")
        print("Type:", type(hdu).__name__)
        print("Data shape:", 
              None if hdu.data is None else hdu.data.shape)