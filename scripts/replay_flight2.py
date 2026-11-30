"""
Replays a flight CSV (from log_flight_sim.py) as a 3D animation.
  PYTHONPATH=. python scripts/replay_flight2.py logs/flights/<file>.csv
  PYTHONPATH=. python scripts/replay_flight2.py logs/flights/<file>.csv --follow 200 --stride 2
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Plane model in body axes (x forward, y right, z down), unit size.
PARTS = [
    ([(-1, 0, 0), (1, 0, 0)], "black", 2.5),            # fuselage
    ([(0.2, -1.3, 0), (0.2, 1.3, 0)], "tab:orange", 3),   # wing
    ([(-1, -0.5, 0), (-1, 0.5, 0)], "tab:orange", 2),     # tailplane
    ([(-1, 0, 0), (-1, 0, -0.6)], "tab:blue", 3),         # fin (points UP)
]
TIPS = [((1, 0, 0), "black", 40),        # nose
        ((0.2, -1.3, 0), "red", 25),     # left wing tip
        ((0.2, 1.3, 0), "limegreen", 25)]  # right wing tip


def rot_body_to_ned(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def to_plot(R, p, centre, s):
    v = R @ np.asarray(p, float) * s          # north, east, down offsets (m)
    return centre[0] + v[1], centre[1] + v[0], centre[2] - v[2]   # east, north, up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--interval", type=int, default=30)   # ms between frames
    ap.add_argument("--stride", type=int, default=1)      # show every Nth step
    ap.add_argument("--follow", type=float, default=0.0)  # 0 = whole flight; else box size (m) that follows the plane
    ap.add_argument("--repeat", action="store_true")
    a = ap.parse_args()

    d = np.genfromtxt(a.csv, delimiter=",", names=True)
    need = ["north_m", "east_m", "alt_m", "roll_deg", "pitch_deg", "yaw_deg"]
    missing = [c for c in need if c not in d.dtype.names]
    if missing:
        raise SystemExit(f"CSV is missing {missing}; make a new one with log_flight_sim.py")
    N, E, H = d["north_m"], d["east_m"], d["alt_m"]
    roll, pitch, yaw = (np.deg2rad(d[c]) for c in ["roll_deg", "pitch_deg", "yaw_deg"])
    inverted = np.cos(roll) * np.cos(pitch) < 0     # past 90 deg of tilt = upside down

    lo = np.array([E.min(), N.min(), H.min()])
    hi = np.array([E.max(), N.max(), H.max()])
    centre = (lo + hi) / 2
    half = max((hi - lo).max() / 2, 25.0) * 1.1
    box = a.follow if a.follow > 0 else half * 2
    s = box * 0.06                                  # plane size

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect((1, 1, 1))                    # equal scale on all axes
    ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)"); ax.set_zlabel("Altitude (m)")
    (trail,) = ax.plot([], [], [], color="gray", lw=1)
    (flip,) = ax.plot([], [], [], "r.", ms=4)       # red dots where it was upside down
    status = fig.text(0.5, 0.88, "", ha="center", fontsize=18, color="red", weight="bold")
    artists = []

    def update(i):
        for art in artists:
            art.remove()
        artists.clear()
        R = rot_body_to_ned(roll[i], pitch[i], yaw[i])
        c = (E[i], N[i], H[i])
        for pts, colour, lw in PARTS:
            xs, ys, zs = zip(*[to_plot(R, p, c, s) for p in pts])
            artists.extend(ax.plot(xs, ys, zs, color=colour, lw=lw))
        for p, colour, size in TIPS:
            x, y, z = to_plot(R, p, c, s)
            artists.append(ax.scatter([x], [y], [z], color=colour, s=size))
        trail.set_data(E[:i + 1], N[:i + 1]); trail.set_3d_properties(H[:i + 1])
        m = inverted[:i + 1]
        flip.set_data(E[:i + 1][m], N[:i + 1][m]); flip.set_3d_properties(H[:i + 1][m])
        ctr, h = (c, a.follow / 2) if a.follow > 0 else (centre, half)
        ax.set_xlim(ctr[0] - h, ctr[0] + h)
        ax.set_ylim(ctr[1] - h, ctr[1] + h)
        ax.set_zlim(ctr[2] - h, ctr[2] + h)
        ax.set_title(f"step {int(d['step'][i])}   bank {d['roll_deg'][i]:.0f}   "
                     f"pitch {d['pitch_deg'][i]:.0f}   alt {H[i]:.0f} m")
        status.set_text("UPSIDE DOWN" if inverted[i] else "")

    anim = FuncAnimation(fig, update, frames=range(0, len(d["step"]), a.stride),
                         interval=a.interval, repeat=a.repeat)
    plt.show()


if __name__ == "__main__":
    main()