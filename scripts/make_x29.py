import os, shutil, math, jsbsim
import xml.etree.ElementTree as ET

ROOT = jsbsim.get_default_root_dir()
AC = os.path.join(ROOT, "aircraft")
SRC = os.path.join(AC, "f16_raw")
TO_IN = {"IN": 1.0, "FT": 12.0, "M": 39.37}

def make(shift_in):
    name = f"x29_like_{shift_in}"
    dst = os.path.join(AC, name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst)
    path = os.path.join(dst, name + ".xml")
    os.rename(os.path.join(dst, "f16_raw.xml"), path)
    tree = ET.parse(path)
    cgs = [l for l in tree.getroot().iter("location") if l.get("name") == "CG"]
    if not cgs:
        raise SystemExit("No CG location found in the XML")
    for loc in cgs:
        x = loc.find("x")
        unit = loc.get("unit", "IN").upper()
        x.text = str(float(x.text) + shift_in / TO_IN[unit])  # +x is aft
    tree.write(path, xml_declaration=True)
    return name, [(c.get("unit"), c.find("x").text) for c in cgs]

def growth(name, kts=200):
    fdm = jsbsim.FGFDMExec(ROOT)
    fdm.set_debug_level(0)
    fdm.load_model(name)
    fdm["ic/h-sl-ft"] = 10000
    fdm["ic/vc-kts"] = kts
    fdm["ic/gamma-deg"] = 0
    fdm.run_ic()
    fdm["propulsion/set-running"] = -1
    try:
        fdm["simulation/do_simple_trim"] = 1
    except Exception:
        return "no trim"
    a0 = fdm["aero/alpha-deg"]
    e0 = fdm["fcs/elevator-cmd-norm"]
    dt = fdm.get_delta_t()
    marks, out = [0.5, 1, 2, 4], []
    for i in range(int(4 / dt)):
        t = i * dt
        fdm["fcs/elevator-cmd-norm"] = e0 + (0.02 if t < 0.2 else 0.0)
        fdm.run()
        a = fdm["aero/alpha-deg"] - a0
        if math.isnan(a) or abs(a) > 60:
            out.append("diverged")
            break
        if marks and t >= marks[0]:
            out.append(f"t={marks.pop(0)}s:{a:+.1f}")
    return "  ".join(out)

for shift in (24, 36, 48, 60):
    name, cg = make(shift)
    print(f"CG +{shift:>2} in (CG x now {cg[0][1]} {cg[0][0]}): {growth(name)}")