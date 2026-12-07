import os, math, jsbsim

ROOT = jsbsim.get_default_root_dir()
SKIP = ("c172p_rc_dr_", "aircraft_template", "ball", "blank", "mk82",
        "pogo", "Submarine", "weather-balloon", "paraglider")
SPEEDS = [80, 120, 200, 300, 450]  # knots to try until a plane trims

def test_plane(name):
    for kts in SPEEDS:
        try:
            fdm = jsbsim.FGFDMExec(ROOT)
            fdm.set_debug_level(0)
            fdm.load_model(name)
            fdm["ic/h-sl-ft"] = 10000
            fdm["ic/vc-kts"] = kts
            fdm["ic/gamma-deg"] = 0
            fdm.run_ic()
            fdm["propulsion/set-running"] = -1
            fdm["simulation/do_simple_trim"] = 1
        except Exception:
            continue
        alpha0 = fdm["aero/alpha-deg"]
        elev0 = fdm["fcs/elevator-cmd-norm"]
        peak_a = peak_phi = 0.0
        dt = fdm.get_delta_t()
        for i in range(int(10 / dt)):
            t = i * dt
            fdm["fcs/elevator-cmd-norm"] = elev0 + (0.05 if t < 0.5 else 0.0)
            fdm.run()
            a = fdm["aero/alpha-deg"] - alpha0
            p = fdm["attitude/phi-deg"]
            if math.isnan(a) or fdm["position/h-sl-ft"] < 0:
                return kts, 999.0
            peak_a = max(peak_a, abs(a))
            peak_phi = max(peak_phi, abs(p))
        return kts, max(peak_a, peak_phi)
    return None, None

results = []
for name in sorted(os.listdir(os.path.join(ROOT, "aircraft"))):
    if name.startswith(SKIP):
        continue
    kts, score = test_plane(name)
    results.append((name, kts, score))

ok = sorted([r for r in results if r[2] is not None], key=lambda r: -r[2])
print(f"{'plane':<16}{'trim kts':>9}{'drift deg':>11}")
for name, kts, score in ok:
    print(f"{name:<16}{kts:>9}{score:>11.1f}")
print("No trim found:", [r[0] for r in results if r[2] is None])