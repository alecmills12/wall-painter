"""
Wall drawing robot - V-plotter static model (Section 4, Modelling and Analysis).

Frame: origin at the top-left corner of the drawing area, x to the right,
y positive DOWNWARDS, all lengths in metres unless noted.
Motors (pulley centres) sit at (-m, -h) and (W_AREA + m, -h).
Drive: GT2 belt over a 20T pulley, counterweight hanging on the outboard side.

Run:  python vplotter_model.py      (prints all Section 4 numbers, saves figures)
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- parameters
W_AREA, H_AREA = 3.10, 1.88  # drawing area (m)
MASS = 0.5  # carriage mass (kg)
G = 9.81
WEIGHT = MASS * G  # carriage weight W (N)

PITCH, TEETH = 0.002, 20  # GT2 belt, 20-tooth pulley
R_PULLEY = PITCH * TEETH / (2 * np.pi)  # pitch radius (m) ~6.37 mm
STEPS_PER_REV, MICROSTEPS = 200, 16
BELT_PER_USTEP = PITCH * TEETH / (STEPS_PER_REV * MICROSTEPS)  # m of belt per microstep

EA_BELT = (
    18_900  # N per unit strain, 6 mm GT2 (Gates 2M GT2 data, scaled from 1 in width)
)
T_MIN, T_MAX = 0.25, 1.5  # usable tension band, in multiples of W
DETENT = 0.02  # assumed stepper detent torque (N m) - check datasheet

GRID = 0.01  # evaluation grid spacing (m)
xs = np.arange(0, W_AREA + 1e-9, GRID)
ys = np.arange(0, H_AREA + 1e-9, GRID)
X, Y = np.meshgrid(xs, ys)


def motors(m, h):
    return np.array([-m, -h]), np.array([W_AREA + m, -h])


# ---------------------------------------------------------------- 4.1 kinematics
def ik_point(x, y, m, h):
    """Point-model inverse kinematics: straight-line distance from each pulley centre."""
    (x1, y1), (x2, y2) = motors(m, h)
    return np.hypot(x - x1, y - y1), np.hypot(x - x2, y - y2)


def ik_belt(x, y, m, h, r=R_PULLEY):
    """Belt length from the counterweight side, including wrap around the pulley.

    The belt hangs to the counterweight on the outboard side, wraps over the top of
    the pulley and leaves at a tangent towards the carriage.  Returned lengths are
    measured from the outboard vertical tangent point (a fixed reference), so only
    changes in length matter.
    """
    out = []
    for side, (px, py) in enumerate(motors(m, h)):
        dx, dy = x - px, y - py  # y is downward
        d = np.hypot(dx, dy)
        # angle of the carriage direction below the horizontal, measured inboard
        psi = np.arctan2(dy, np.abs(dx))  # 0 = horizontal inboard, pi/2 = straight down
        gamma = np.arccos(
            np.clip(r / d, -1, 1)
        )  # angle between PC and P->tangent point
        # wrap from outboard vertical tangent (pi from inboard horizontal), over the top,
        # to the tangent point:  phi = pi - (gamma - psi)  measured in the motor's own frame
        phi = np.pi - gamma + psi
        out.append(r * phi + np.sqrt(d**2 - r**2))
    return out[0], out[1]


def fk_point(L1, L2, m, h):
    """Forward kinematics for the point model (intersection of two circles)."""
    D = W_AREA + 2 * m
    u = (L1**2 - L2**2 + D**2) / (2 * D)
    v = np.sqrt(np.maximum(L1**2 - u**2, 0))
    return u - m, v - h


# ---------------------------------------------------------------- 4.2 tension
def tensions(m, h, x=X, y=Y):
    """Static belt tensions at the carriage (multiples of W)."""
    (x1, y1), (x2, y2) = motors(m, h)
    ax, ay = x1 - x, y1 - y
    bx, by = x2 - x, y2 - y
    la, lb = np.hypot(ax, ay), np.hypot(bx, by)
    ux, uy, vx, vy = ax / la, ay / la, bx / lb, by / lb
    # T1*u + T2*v = (0, -1)   (weight acts +y, so belts must pull -y)
    det = ux * vy - uy * vx
    T1 = (0 * vy - (-1) * vx) / det
    T2 = (ux * (-1) - uy * 0) / det
    return T1, T2


def usable(m, h):
    T1, T2 = tensions(m, h)
    return (np.minimum(T1, T2) >= T_MIN) & (np.maximum(T1, T2) <= T_MAX)


# ---------------------------------------------------------------- 4.3 resolution
def resolution(m, h, x=X, y=Y, eps=1e-6):
    """Carriage movement (m) for one microstep of each motor alone; returns the larger."""
    L1, L2 = ik_point(x, y, m, h)
    L1x, L2x = ik_point(x + eps, y, m, h)
    L1y, L2y = ik_point(x, y + eps, m, h)
    a, b = (L1x - L1) / eps, (L1y - L1) / eps
    c, d = (L2x - L2) / eps, (L2y - L2) / eps
    det = a * d - b * c
    # J^-1 columns = carriage motion per unit change of L1 and of L2
    m1 = np.hypot(d, -c) / np.abs(det)
    m2 = np.hypot(-b, a) / np.abs(det)
    return np.maximum(m1, m2) * BELT_PER_USTEP


# ---------------------------------------------------------------- stretch / counterweight
def stretch_mm(T_newton, L):
    return T_newton * L / EA_BELT * 1000


def counterweight_study(m, h, mask):
    """Best counterweight (fraction of W per side) and the worst unpowered torque."""
    T1, T2 = tensions(m, h)
    Tm = np.concatenate([T1[mask], T2[mask]]) * WEIGHT
    best = None
    for f in np.linspace(0, 2, 401):
        worst = np.max(np.abs(Tm - f * WEIGHT)) * R_PULLEY
        if best is None or worst < best[1]:
            best = (f, worst)
    no_cw = np.max(Tm) * R_PULLEY
    return best[0], best[1], no_cw


# ---------------------------------------------------------------- 4.6 job time
def move_time(d, v_max=0.15, a=0.5):
    """Trapezoidal / triangular move time (s) for distance d (m)."""
    d_tri = v_max**2 / a
    return np.where(d < d_tri, 2 * np.sqrt(d / a), d / v_max + v_max / a)


def job_time_h(n_dots, mean_move, settle, pen=0.3):
    t = move_time(mean_move) + settle + pen
    return n_dots * t / 3600, t


# ================================================================== main
if __name__ == "__main__":
    print(
        f"Pulley pitch radius {R_PULLEY * 1000:.2f} mm, belt per microstep {BELT_PER_USTEP * 1000:.4f} mm"
    )

    configs = {
        "Corners (m=0, h=0.5)": (0.0, 0.5),
        "Outboard (m=0.5, h=0.7)": (0.5, 0.7),
    }

    # 4.1 wrap correction size
    for name, (m, h) in configs.items():
        Lp1, _ = ik_point(X, Y, m, h)
        Lb1, _ = ik_belt(X, Y, m, h)
        err = Lb1 - Lp1
        print(
            f"[4.1] {name}: pulley wrap effect varies by {(err.max() - err.min()) * 1000:.1f} mm over the area"
        )

    # 4.1 FK round trip check
    L1, L2 = ik_point(1.2, 0.9, 0.5, 0.7)
    print("[4.1] FK round trip (1.2, 0.9) ->", np.round(fk_point(L1, L2, 0.5, 0.7), 6))

    # 4.2 / 4.4 tension and usable area
    for name, (m, h) in configs.items():
        T1, T2 = tensions(m, h)
        mask = usable(m, h)
        print(
            f"[4.2/4.4] {name}: Tmax {np.max(np.maximum(T1, T2)):.2f} W, Tmin {np.min(np.minimum(T1, T2)):.2f} W, "
            f"usable {mask.mean() * 100:.0f}%"
        )
        Tmax_N = np.max(np.maximum(T1, T2)[mask]) * WEIGHT
        Tmin_N = np.min(np.minimum(T1, T2)[mask]) * WEIGHT
        Lmax = np.max(ik_point(X, Y, m, h)[0])
        print(
            f"        belt tension in usable area {Tmin_N:.1f}-{Tmax_N:.1f} N; "
            f"stretch at Lmax {Lmax:.2f} m: {stretch_mm(Tmin_N, Lmax):.2f}-{stretch_mm(Tmax_N, Lmax):.2f} mm"
        )
        f, worst, no_cw = counterweight_study(m, h, mask)
        print(
            f"        counterweight {f:.2f} W per side ({f * MASS * 1000:.0f} g): worst unpowered torque "
            f"{worst * 1000:.0f} mN m (no counterweight {no_cw * 1000:.0f} mN m; detent assumed {DETENT * 1000:.0f})"
        )

    # 4.3 resolution
    for name, (m, h) in configs.items():
        res = resolution(m, h)
        mask = usable(m, h)
        print(
            f"[4.3] {name}: movement per microstep {res[mask].min() * 1000:.4f}-{res[mask].max() * 1000:.4f} mm in usable area"
        )

    # 4.5 anchor spacing sweep
    ms = np.arange(0, 0.81, 0.1)
    hs = [0.1, 0.3, 0.5, 0.7, 1.0]
    sweep = {h: [usable(m, h).mean() * 100 for m in ms] for h in hs}
    print("[4.5] usable % (rows h, cols m=0..0.8):")
    for h in hs:
        print(f"   h={h:.1f}: " + " ".join(f"{v:4.0f}" for v in sweep[h]))

    # 4.6 job time
    for dots, spacing in [(19_000, None), (52_000, None)]:
        A = W_AREA * H_AREA
        mean_move = 0.9 * np.sqrt(
            A / dots
        )  # NN tour ~0.9x mean spacing (from 3.5.4 test: 21.6 mm at 24.1 mm spacing)
        for settle in [1.0, 0.4]:
            hrs, t = job_time_h(dots, mean_move, settle)
            print(
                f"[4.6] {dots} dots, move {mean_move * 1000:.0f} mm ({float(move_time(mean_move)):.2f} s), "
                f"settle {settle} s -> {float(t):.2f} s/dot, {float(hrs):.1f} h"
            )

    # ---------------------------------------------------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (name, (m, h)) in zip(axs, configs.items()):
        T1, T2 = tensions(m, h)
        tmin = np.minimum(T1, T2)
        mask = usable(m, h)
        cs = ax.contourf(
            X, Y, tmin, levels=np.linspace(0, 1.6, 17), cmap="Blues", extend="max"
        )
        ax.contourf(X, Y, ~mask, levels=[0.5, 1.5], colors="none", hatches=["///"])
        ax.contour(X, Y, mask.astype(float), levels=[0.5], colors="k", linewidths=1)
        ax.set_title(f"{name}: {mask.mean() * 100:.0f}% usable", fontsize=10)
        ax.set_xlim(0, W_AREA)
        ax.set_ylim(H_AREA, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m, down)")
    fig.colorbar(cs, ax=axs, label="Lower belt tension (× W)", shrink=0.9)
    fig.savefig("fig_tension_maps.png", dpi=200, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for h in hs:
        ax.plot(ms, sweep[h], marker="o", label=f"h = {h} m")
    ax.axhline(70, color="r", ls="--", lw=1)
    ax.text(0.62, 71.5, "R1 limit (70%)", color="r", fontsize=9)
    ax.set_xlabel("Motor offset outboard of drawing area, m (m)")
    ax.set_ylabel("Usable drawing area (%)")
    ax.set_ylim(40, 101)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig("fig_anchor_sweep.png", dpi=200, bbox_inches="tight")
    print("Figures saved.")


# ================================================================== extra analyses (4.2 / 4.6)
def carriage_mode_hz(m, h, x=X, y=Y):
    """Lowest in-plane natural frequency of the carriage held by two elastic belts (Hz)."""
    (x1, y1), (x2, y2) = motors(m, h)
    T1, T2 = tensions(m, h, x, y)
    K = np.zeros(x.shape + (2, 2))
    for (px, py), T in (((x1, y1), T1), ((x2, y2), T2)):
        dx, dy = px - x, py - y
        L = np.hypot(dx, dy)
        u = np.stack([dx / L, dy / L], -1)
        uu = u[..., :, None] * u[..., None, :]
        K += (EA_BELT / L)[..., None, None] * uu + (T * WEIGHT / L)[..., None, None] * (
            np.eye(2) - uu
        )
    lam = np.linalg.eigvalsh(K)[..., 0]
    return np.sqrt(lam / MASS) / (2 * np.pi)


def belt_string_hz(T_newton, L, mu=0.0088):
    """Fundamental transverse frequency of a belt span (Hz); mu = 8.8 g/m for 6 mm GT2."""
    return np.sqrt(T_newton / mu) / (2 * L)


if __name__ == "__main__":
    for name, (m, h) in {"Corners": (0.0, 0.5), "Outboard": (0.5, 0.7)}.items():
        mask = usable(m, h)
        f = carriage_mode_hz(m, h)
        L1, L2 = ik_point(X, Y, m, h)
        Lu = np.concatenate([L1[mask], L2[mask]])
        print(
            f"[4.2] {name}: carriage in-plane mode {f[mask].min():.1f}-{f[mask].max():.1f} Hz; "
            f"belt length range {Lu.min():.2f}-{Lu.max():.2f} m (counterweight travel {Lu.max() - Lu.min():.2f} m); "
            f"motor height above area top {h} m"
        )
        T1, T2 = tensions(m, h)
        Lmax = Lu.max()
        print(
            f"      belt string mode at 1.2 N, {Lmax:.1f} m: {belt_string_hz(1.2, Lmax):.1f} Hz; at 7.4 N: {belt_string_hz(7.4, Lmax):.1f} Hz"
        )
    budget = 8 * 3600 / 19000
    print(
        f"[4.6] R6 per-dot budget for 19 000 dots: {budget:.2f} s -> settle allowance {budget - 0.36 - 0.3:.2f} s"
    )
