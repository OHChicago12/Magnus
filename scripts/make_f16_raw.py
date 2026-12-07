import os, shutil, math, jsbsim
import xml.etree.ElementTree as ET

ROOT = jsbsim.get_default_root_dir()
SRC = os.path.join(ROOT, "aircraft", "f16")
DST = os.path.join(ROOT, "aircraft", "f16_raw")

# surface actuator -> its new input (the raw pilot command, no feedback)
REWIRE = {
    "fcs/elevator-position-normalized": "fcs/elevator-cmd-limiter",  # cmd + trim
    "fcs/aileron-position": "fcs/aileron-cmd-norm",
    "fcs/rudder-position": "fcs/rudder-cmd-norm",
}

# 1. copy the plane and rename its main file
if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)
xml_path = os.path.join(DST, "f16_raw.xml")
os.rename(os.path.join(DST, "f16.xml"), xml_path)

# 2. rewire the three actuators
tree = ET.parse(xml_path)
done = set()
for comp in tree.getroot().find("flight_control").iter("kinematic"):
    name = comp.get("name")
    if name in REWIRE:
        comp.find("input").text = REWIRE[name]
        done.add(name)
tree.write(xml_path, xml_declaration=True)
print("rewired:", sorted(done))
print("missed:", sorted(set(REWIRE) - done))

# 3. compare drift (deg) with no control input after a small elevator nudge
def drift(name, kts=200):
    fdm = jsbsim.FGFDMExec(ROOT)
    fdm.set_debug_level(0)
    fdm.load_model(name)
    fdm["ic/h-sl-ft"] = 10000
    fdm["ic/vc-kts"] = kts
    fdm["ic/gamma-deg"] = 0
    fdm.run_ic()
    fdm["propulsion/set-running"] = -1
    fdm["simulation/do_simple_trim"] = 1
    a0 = fdm["aero/alpha-deg"]
    e0 = fdm["fcs/elevator-cmd-norm"]
    dt = fdm.get_delta_t()
    peak = 0.0
    for i in range(int(10 / dt)):
        fdm["fcs/elevator-cmd-norm"] = e0 + (0.05 if i * dt < 0.5 else 0.0)
        fdm.run()
        a = fdm["aero/alpha-deg"] - a0
        if math.isnan(a) or fdm["position/h-sl-ft"] < 0:
            return 999.0
        peak = max(peak, abs(a), abs(fdm["attitude/phi-deg"]))
    return peak

for n in ("f16", "f16_raw"):
    try:
        print(f"{n:<8} drift deg: {drift(n):.1f}")
    except Exception as e:
        print(f"{n:<8} failed: {e}")