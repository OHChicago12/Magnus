import sys, pathlib, copy, os
import xml.etree.ElementTree as ET
import jsbsim
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.airframe_dr import _scale_function, AUTHORITY, DAMPING, STABILITY

root_dir = jsbsim.get_default_root_dir()
for plane in ["c172p_rc", "t6texan2"]:
    path = os.path.join(root_dir, "aircraft", plane, plane + ".xml")
    root = ET.parse(path).getroot()
    print(f"\n== {plane} ==")
    for n in AUTHORITY + DAMPING + STABILITY:
        ok = _scale_function(copy.deepcopy(root), n, 1.0)
        print(f"  {n:8} {'scalable' if ok else 'NOT FOUND/skipped'}")
    if plane == "t6texan2":
        aero = root.find("aerodynamics")
        for axis in aero.findall("axis"):
            print(f"  axis {axis.get('name')}:")
            for fn in axis.findall("function"):
                print("     ", fn.get("name"))