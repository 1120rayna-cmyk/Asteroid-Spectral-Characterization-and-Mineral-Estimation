import xml.etree.ElementTree as ET

path = r"C:\Users\ffgon\Downloads\OSIRIS_REx_OVIRS_Bennu.xml"

tree = ET.parse(path)
root = tree.getroot()

print("===== DOCUMENT IDENTIFICATION =====")

for element in root.iter():
    tag = element.tag.split("}")[-1]
    value = (element.text or "").strip()

    if value and any(word in tag.lower() for word in [
        "title", "identifier", "description", "file_name",
        "logical_identifier", "name"
    ]):
        print(f"{tag}: {value}")

print("\n===== SCIL3A REFERENCES =====")

for element in root.iter():
    value = (element.text or "").strip()

    if "scil3a" in value.lower():
        print(value)