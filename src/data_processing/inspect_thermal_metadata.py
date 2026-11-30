from pathlib import Path
from astropy.io import fits
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]

fits_path = (
    ROOT / "data" / "raw" / "ovirs_detailed_survey"
    / "20190307T172835S205_ovr_scil3c_calv2.fits"
)

xml_path = (
    ROOT / "data" / "raw" / "ovirs_detailed_survey"
    / "OSIRIS_REx_OVIRS_Bennu.xml"
)

print("\n===== FITS HEADER INVESTIGATION =====")

with fits.open(fits_path) as hdul:
    header = hdul[0].header

    keywords = [
        "BUNIT", "PRODUCT", "PROCESS", "CALIB",
        "LEVEL", "IOF", "REFLECT", "THERMAL",
        "CORRECT", "VERSION", "DATE_OBS"
    ]

    for key in keywords:
        for actual_key in header:
            if key in actual_key.upper():
                print(actual_key, ":", header[actual_key])

print("\n===== XML THERMAL / CALIBRATION METADATA =====")

tree = ET.parse(xml_path)
root = tree.getroot()

terms = [
    "thermal", "calibr", "reflect",
    "radiance", "iof", "processing",
    "correction", "level"
]

for element in root.iter():
    tag = element.tag.split("}")[-1]
    value = (element.text or "").strip()

    if value and any(term in tag.lower() for term in terms):
        print(f"{tag}: {value}")

    if value and any(term in value.lower() for term in terms):
        print(f"{tag}: {value}")
