"""Make the report figures. Run this file; PNGs are saved to figures/."""
import os
import matplotlib.pyplot as plt
import numpy as np

from Analysis import AREA_H, make_grid, tension_map
from kinematics import AREA_W

M, H, MASS = 0.0, 0.5, 0.5          # outboard layout, 0.5 kg carriage
W = MASS * 9.81
os.makedirs("figures", exist_ok=True)

X, Y = make_grid()
T1, T2 = tension_map(X,Y,M,H,MASS)

T_max = np.maximum(T1,T2)
T_min = np.minimum(T1,T2)

# ---- step 6i: colour map of the highest tension, as a multiple of W
fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(T_max / W, extent=[0, AREA_W, AREA_H, 0], cmap="viridis")
fig.colorbar(im, ax=ax, label="Highest belt tension / W")

# ---- step 6j: usable-band limits from Table 11
upper = ax.contour(X, Y, T_max / W, levels=[1.5], colors="red", linewidths=1.5)
lower = ax.contour(X, Y, T_min / W, levels=[0.25], colors="orange", linewidths=1.5)
ax.clabel(upper, fmt="1.5W", fontsize=8)
ax.clabel(lower, fmt="0.25W", fontsize=8)

# ---- step 6k: labels and save
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m), down from top of drawing area")
ax.set_title(f"Belt tension, outboard layout (m = {M} m, h = {H} m, mass = {MASS} kg)")
fig.savefig("figures/tension_map.png", dpi=200, bbox_inches="tight")
print("Saved figures/tension_map.png")
print(f"Peak tension: {T_max.max():.2f} N = {T_max.max() / W:.2f} W")
print(f"Lowest tension: {T_min.min():.2f} N = {T_min.min() / W:.2f} W")

usable = (T_max <= 1.5 * W) & (T_min >= 0.25 * W)
print(f"Usable by tension: {usable.mean() * 100:.1f}%")