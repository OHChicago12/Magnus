import os, jsbsim
import xml.etree.ElementTree as ET

ROOT = jsbsim.get_default_root_dir()
path = os.path.join(ROOT, "aircraft", "f16", "f16.xml")
tree = ET.parse(path)
fc = tree.getroot().find("flight_control")
print("flight_control file attr:", None if fc is None else fc.get("file"))

for ch in (fc.findall("channel") if fc is not None else []):
    print(f"\nCHANNEL {ch.get('name')}")
    for comp in ch:
        ins = [i.text.strip() for i in comp.findall("input")]
        out = comp.find("output")
        print(f"  {comp.tag:<16}{comp.get('name'):<28}in={ins}  out={out.text.strip() if out is not None else '-'}")