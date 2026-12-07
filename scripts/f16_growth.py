import math, jsbsim

ROOT = jsbsim.get_default_root_dir()

def run(name, kts):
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
    marks = {1: None, 3: None, 6: None, 10: None}
    for i in range(int(10 / dt)):
        t = i * dt
        fdm["fcs/elevator-cmd-norm"] = e0 + (0.05 if t < 0.5 else 0.0)
        fdm.run()
        for m in marks:
            if marks[m] is None and t >= m:
                marks[m] = fdm["aero/alpha-deg"] - a0
        if math.isnan(fdm["aero/alpha-deg"]):
            return "diverged"
    return "  ".join(f"t={m}s:{v:+.1f}" for m, v in marks.items() if v is not None)

for kts in (160, 200, 300, 450):
    for n in ("f16", "f16_raw"):
        print(f"{kts} kts {n:<8}", run(n, kts))