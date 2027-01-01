"""
is_drawable.py — which points on the wall can the robot actually reach and hold?

A point (x, z) is drawable if:
  1. it's inside the drawing margins
  2. both belts are in tension (T >= T_MIN)   -> belt never goes slack
  3. neither belt is overloaded  (T <= T_MAX) -> motor doesn't skip steps
  4. (optional) the belts aren't too close to flat / too close together

Frame: x to the right, z up, origin at the bottom-left corner of the wall.
Units: mm and N throughout (convert g -> N once, up front).

Fill in the TODOs. Test each function on its own before moving on.
"""
import numpy as np

# ---------------------------------------------------------------- parameters
# check every number here against your own geometry/kinematics file.
WALL_W = 3100.0               # mm, wall width (check)
PULLEY_Z = 2150.0             # mm, height of pulley centres
P1 = np.array([60.0, PULLEY_Z])            # left pulley  (x, z)
P2 = np.array([WALL_W - 60.0, PULLEY_Z])   # right pulley (x, z)

MARGIN_SIDE = 150.0           # mm, keep away from the side edges
MARGIN_TOP = 410.0            # mm, below the pulleys
MARGIN_BOTTOM = 240.0         # mm, above the skirting / floor

CARRIAGE_MASS = 0.60          # kg — TODO: weigh it with pen + servo + camera
G = 9.81
W = CARRIAGE_MASS * G         # N, carriage weight

PULLEY_R = 6.37               # mm, GT2 20T pitch radius (20 * 2 mm / 2π)
HOLD_TORQUE = 0.165           # N·m —  measure / datasheet
SAFETY = 0.5                  # use only 50% of holding torque
T_MIN = 2.0                   # N, minimum belt tension (stay taut)
# HINT: T_MAX comes from torque / radius. Watch the units (N·m vs mm).
T_MAX = SAFETY * HOLD_TORQUE/ (PULLEY_R /1000)            # TODO

MIN_ANGLE_DEG = 10.0          # optional check, see belt_angle_ok()

BELT_MIN = 600.0
BELT_MAX = 3200.0

# ---------------------------------------------------------------- 1. margins
def in_margins(x, z):
    """True if (x, z) is inside the drawing area.

    HINT: four comparisons joined with `and` (or `&` if x, z are numpy arrays).
    The top limit is relative to PULLEY_Z, not the wall top.
    """
    left_ok = x>= MARGIN_SIDE
    right_ok = x <= WALL_W - MARGIN_SIDE
    bottom_ok = z >= MARGIN_BOTTOM
    top_ok = z <= PULLEY_Z - MARGIN_TOP

    return left_ok and right_ok and bottom_ok and top_ok

assert in_margins(1550, 1000)        # middle: inside
assert not in_margins(1550, 2100)    # too high
assert not in_margins(50, 1000)      # too far left

# ---------------------------------------------------------------- 2. geometry
def unit_vectors(x, z):
    """Unit vectors from the carriage (x, z) towards each pulley.

    Returns u1, u2 (each a length-2 array).

    HINT: vector = pulley - carriage, then divide by its length (np.linalg.norm).
    Sanity check: at the centre of the wall, u1 should point up-left and
    u2 up-right, mirror images of each other.
    """
    # TODO
    c = np.array([x,z])

    v1 = P1 - c
    v2 = P2 - c

    u1 = v1 / np.linalg.norm(v1)
    u2 = v2 / np.linalg.norm(v2)

    return u1, u2

u1, u2 = unit_vectors(1550, 1000)
print(u1, u2)
print(np.linalg.norm(u1), np.linalg.norm(u2))

# ---------------------------------------------------------------- 3. statics
def belt_tensions(x, z):
    """Solve for the belt tensions T1, T2 at the carriage.

    Force balance on the carriage (2 equations, 2 unknowns):
        T1 * u1 + T2 * u2 + [0, -W] = 0

    HINT: write it as A @ [T1, T2] = b
          A's COLUMNS are u1 and u2   ->  np.column_stack((u1, u2))
          b = [0, W]
          then np.linalg.solve(A, b)

    Sanity checks:
      - at the centre, T1 == T2
      - move the carriage left -> T1 goes up, T2 goes down
      - as z approaches PULLEY_Z the tensions blow up (belts go flat)

    Think: the counterweights don't appear here. Why not? Where DO they appear?
    (Hint: motor torque = (belt tension - counterweight pull) * radius.)
    """
    u1,u2 = unit_vectors(x,z)
    A = np.column_stack((u1,u2))
    b = np.array([0,W])
    T1,T2 = np.linalg.solve(A,b)
    return T1, T2

# ---------------------------------------------------------------- 4. angle
def belt_ok(x, z):
    """True if the left weight is still partly inside its pipe."""
    c = np.array([x, z])              # where the carriage is
    v = P1 - c                        # arrow from the carriage to the left pulley
    length = np.linalg.norm(v)        # how long that arrow is, in mm
    return BELT_MIN <= length <= BELT_MAX


assert belt_ok(1550, 1550) 
print(True)                     # home
assert belt_ok(2450, 240)
print(True)                     # far bottom corner
assert not belt_ok(300, 1740)  
print(False)                 # too close to the left pulley


# ---------------------------------------------------------------- the main one
def is_drawable(x, z):
    if not in_margins(x, z):
        return False
    if not belt_ok(x, z):           # new
        return False
    T1, T2 = belt_tensions(x, z)
    tight_enough = T1 >= T_MIN and T2 >= T_MIN
    not_too_much = T1 <= T_MAX and T2 <= T_MAX
    return tight_enough and not_too_much

print("margins ok:", in_margins(1550, 1000))
print("tensions:  ", belt_tensions(1550, 1000))
print("limits:    ", T_MIN, T_MAX)

#assert is_drawable(1550, 1000)          # middle
#assert not is_drawable(1550, 2100)      # too high
#assert not is_drawable(200, 300)        # far belt too slack




# ---------------------------------------------------------------- area study
def drawable_map(step=20.0):
    """Evaluate is_drawable on a grid over the whole wall.

    HINT: np.arange for xs and zs, two nested loops (fine for now — it's
    ~15 000 points), store results in a 2D bool array mask[iz, ix].
    Drawable area (m²) = mask.sum() * step**2 / 1e6.

    Later: plot with plt.imshow(mask, origin="lower", extent=[...]) and
    overlay a colour map of max(T1, T2) to see where the limits bite.
    """
    xs = np.arange(0, WALL_W, step)       # 0, 20, 40, ... across the wall
    zs = np.arange(0, PULLEY_Z, step)     # 0, 20, 40, ... up the wall
    mask = np.zeros((len(zs), len(xs)), dtype=bool)    # a grid of False

    for row in range(len(zs)):            # row = 0, 1, 2, ...
        for col in range(len(xs)):        # col = 0, 1, 2, ...
            x = xs[col]                   # the actual position in mm
            z = zs[row]
            mask[row, col] = is_drawable(x,z)          # is (x, z) drawable?

    area = mask.sum() * step * step / 1e6         # area of one square, in mm²
    return xs, zs, mask, area

# ---------------------------------------------------------------- 

    """
if __name__ == "__main__":
    # Quick tests — fill these in as you go.
    cx = WALL_W / 2
    print("centre tensions:", belt_tensions(cx, 1000.0))      # expect equal
    print("left tensions:  ", belt_tensions(500.0, 1000.0))   # expect T1 > T2
    print("top centre ok?  ", is_drawable(cx, PULLEY_Z - 50)) # expect False
    print("middle ok?      ", is_drawable(cx, 1000.0))        # expect True

    xs, zs, mask, area = drawable_map()
#print(f"area: {area:.2f} m²")

# 1. the total is about right
assert 3.2 < area < 3.4

# 2. the middle of the wall is drawable, the bottom-left corner isn't
assert mask[50, 78]            # row 50 = z 1000, col 78 = x 1560
assert not mask[0, 0]          # x 0, z 0

# 3. the left half mirrors the right half
assert np.array_equal(mask[:, 1:], mask[:, 1:][:, ::-1])

print("all good")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle


def plot_map(cx, cz):
    Drawable map with the robot drawn on top. (cx, cz) = where to put the carriage.
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(mask, origin="lower", extent=[0, WALL_W, 0, PULLEY_Z], cmap="Blues", alpha=0.6)

    # skirting at the bottom, board at the top
    ax.add_patch(Rectangle((0, 0), WALL_W, 170, color="tan"))
    ax.add_patch(Rectangle((0, 2080), WALL_W, 100, color="tan"))

    for pulley, pipe_x in ((P1, 25), (P2, WALL_W - 68)):
        # pipe (43 mm wide)
        ax.add_patch(Rectangle((pipe_x, 200), 43, 1800, facecolor="lightgrey", edgecolor="grey"))
        # counterweight: drops 1 mm for every 2 mm the belt gets shorter
        belt = np.hypot(pulley[0] - cx, pulley[1] - cz)
        weight_z = 2030 - (3464 - belt) / 2
        ax.add_patch(Rectangle((pipe_x + 4, weight_z - 375), 35, 300, color="dimgrey"))
        # motor (42 mm square) and belt
        ax.add_patch(Rectangle((pulley[0] - 21, pulley[1] - 21), 42, 42, color="black"))
        ax.plot([pulley[0], cx], [pulley[1], cz], color="black", linewidth=1)

    # carriage plate (130 mm across) and pen
    ax.add_patch(Circle((cx, cz), 65, facecolor="orange", edgecolor="black", zorder=3))
    ax.add_patch(Circle((cx, cz), 9, color="black", zorder=4))

    ax.set_xlim(-20, WALL_W + 20)
    ax.set_ylim(0, 2200)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_title(f"Drawable area: {area:.2f} m²")
    fig.savefig("drawable_map.png", dpi=150)
    plt.show()


plot_map(1550, 1000)

    """
    