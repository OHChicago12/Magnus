import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

csv = sys.argv[1]
save = "--save" in sys.argv
stride = 1

d = pd.read_csv(csv)
N, E, U = d["north_m"].values, d["east_m"].values, d["alt_m"].values
roll, pitch, yaw = np.radians(d[["roll_deg", "pitch_deg", "yaw_deg"]].values.T)

def rot(phi, th, psi):
    cr, sr, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

span = max(np.ptp(N), np.ptp(E), np.ptp(U), 1.0)
L = span * 0.15
parts = {
    "body": np.array([[L, 0, 0], [-L, 0, 0]]),
    "wing": np.array([[0, -L, 0], [0, L, 0]]),
    "fin": np.array([[-L * 0.8, 0, 0], [-L * 0.8, 0, -L * 0.4]]),
}

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
c = np.array([N.mean(), E.mean(), U.mean()])
h = span * 0.6
ax.set_xlim(c[1] - h, c[1] + h)
ax.set_ylim(c[0] - h, c[0] + h)
ax.set_zlim(c[2] - h, c[2] + h)
ax.set_xlabel("East (m)")
ax.set_ylabel("North (m)")
ax.set_zlabel("Altitude (m)")

trail, = ax.plot([], [], [], lw=1, color="gray")
lines = {k: ax.plot([], [], [], lw=3)[0] for k in parts}
txt = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)

def update(i):
    trail.set_data_3d(E[:i + 1], N[:i + 1], U[:i + 1])
    R = rot(roll[i], pitch[i], yaw[i])
    for k, pts in parts.items():
        w = pts @ R.T
        lines[k].set_data_3d(E[i] + w[:, 1], N[i] + w[:, 0], U[i] - w[:, 2])
    txt.set_text(f"step {i}   bank {np.degrees(roll[i]):.0f} deg   alt {U[i]:.0f} m")

anim = FuncAnimation(fig, update, frames=range(0, len(d), stride), interval=100, repeat_delay=1000)
if save:
    anim.save(csv.replace(".csv", ".gif"), writer=PillowWriter(fps=30))
else:
    plt.show()