import math
import sys
from pathlib import Path

import numpy as np

# Let this file find is_drawable.py in the folder above tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import is_drawable as d          # d.something = that thing inside is_drawable.py

CX = d.WALL_W / 2                # middle of the wall
LEFT, RIGHT = d.MARGIN_SIDE, d.WALL_W - d.MARGIN_SIDE
BOTTOM, TOP = d.MARGIN_BOTTOM, d.PULLEY_Z - d.MARGIN_TOP

# ---------------------------------------------------------------- margins
# Test 33: exactly on each edge counts as inside
for x, z in [(LEFT, 1000), (RIGHT, 1000), (CX, BOTTOM), (CX, TOP)]:
    assert d.in_margins(x, z), f"edge point {(x, z)} should be inside"

# Test 34: 1 mm past each edge is outside
for x, z in [(LEFT - 1, 1000), (RIGHT + 1, 1000), (CX, BOTTOM - 1), (CX, TOP + 1)]:
    assert not d.in_margins(x, z), f"{(x, z)} is past the edge, should be outside"

print("Margin tests passed")

# ---------------------------------------------------------------- unit vectors
# Test 35: both are 1 long, and walking along them gets you to the pulleys
for x, z in [(CX, 1000), (400, 1500), (2700, 300)]:
    u1, u2 = d.unit_vectors(x, z)
    assert math.isclose(np.linalg.norm(u1), 1) and math.isclose(np.linalg.norm(u2), 1)
    start = np.array([x, z])
    assert np.allclose(start + u1 * np.linalg.norm(d.P1 - start), d.P1), "u1 misses the left pulley"
    assert np.allclose(start + u2 * np.linalg.norm(d.P2 - start), d.P2), "u2 misses the right pulley"

print("Unit vector tests passed")

# ---------------------------------------------------------------- belt tensions
# Test 36: hand calculation at the centre: each belt holds half the weight
#          T = W / (2 sin(theta)), where sin(theta) = vertical drop / belt length
drop = d.PULLEY_Z - 1000
belt = math.hypot(CX - d.P1[0], drop)
T_hand = d.W / (2 * drop / belt)
T1, T2 = d.belt_tensions(CX, 1000)
assert math.isclose(T1, T_hand) and math.isclose(T2, T_hand), f"{T1}, {T2} vs hand calc {T_hand}"

# Test 37: forces balance (sideways parts cancel, upward parts hold the weight)
for x, z in [(300, 1600), (900, 400), (2500, 1200)]:
    u1, u2 = d.unit_vectors(x, z)
    T1, T2 = d.belt_tensions(x, z)
    assert np.allclose(T1 * u1 + T2 * u2, [0, d.W]), f"forces don't balance at {(x, z)}"

# Test 38: mirror the point left to right and the two tensions swap
T1, T2 = d.belt_tensions(700, 900)
T1_mirror, T2_mirror = d.belt_tensions(d.WALL_W - 700, 900)
assert math.isclose(T1, T2_mirror) and math.isclose(T2, T1_mirror), "left and right don't mirror"
assert T1 > T2, "on the left side, the left belt should pull harder"

# Test 39: higher up = flatter belts = more tension
assert d.belt_tensions(CX, 1700)[0] > d.belt_tensions(CX, 1000)[0] > d.belt_tensions(CX, 300)[0]

# Test 40: T_MAX units. 0.5 * 0.165 N m on a 6.37 mm pulley is about 13 N (not 0.013 or 13000)
assert 5 < d.T_MAX < 30, f"T_MAX = {d.T_MAX:.4g} N, check mm vs m"

print("Tension tests passed")

# ---------------------------------------------------------------- is_drawable
# Test 41: points that should work
for x, z in [(CX, 1000), (CX, BOTTOM), (CX, TOP), (800, 1000), (2300, 1000)]:
    assert d.is_drawable(x, z), f"{(x, z)} should be drawable, tensions {d.belt_tensions(x, z)}"

# Test 42: points outside the margins
for x, z in [(CX, 2100), (CX, 100), (50, 1000), (3050, 1000)]:
    assert not d.is_drawable(x, z), f"{(x, z)} is outside the margins"

# Test 43: inside the margins, but the far belt is too slack (both bottom corners)
for x, z in [(200, 300), (2900, 300)]:
    assert d.in_margins(x, z), "this test needs a point inside the margins"
    assert min(d.belt_tensions(x, z)) < d.T_MIN
    assert not d.is_drawable(x, z), f"{(x, z)} has a slack belt, should be False"

# Test 44: right on a pulley says False instead of crashing
assert not d.is_drawable(*d.P1) and not d.is_drawable(*d.P2)

# Test 45: the overload check works for each belt. Nothing on the wall reaches the real
#          T_MAX, so lower it for a moment to just under the harder-pulling belt
real_T_MAX = d.T_MAX
for x in (1000, 2100):           # left belt pulls harder, then right belt
    assert d.is_drawable(x, 1500)
    d.T_MAX = max(d.belt_tensions(x, 1500)) - 0.01
    assert not d.is_drawable(x, 1500), "overloaded belt should be False"
    d.T_MAX = real_T_MAX         # put it back

print("is_drawable tests passed")

# ---------------------------------------------------------------- the whole map
xs, zs, mask, area = d.drawable_map()

# Test 46: rows are z and columns are x (easy to swap by accident)
assert mask.shape == (len(zs), len(xs)), f"mask is {mask.shape}"
for row, col in [(50, 78), (15, 10), (80, 30), (20, 100)]:
    assert mask[row, col] == d.is_drawable(xs[col], zs[row]), f"mask wrong at {(row, col)}"

# Test 47: the area adds up, and can't be bigger than the margin rectangle
assert math.isclose(area, mask.sum() * 20 * 20 / 1e6)
assert 0 < area < (RIGHT - LEFT) * (TOP - BOTTOM) / 1e6

# Test 48: a finer grid gives nearly the same area, so 20 mm steps are fine enough
area_fine = d.drawable_map(step=10)[3]
print(f"  area: {area:.2f} m² with 20 mm steps, {area_fine:.2f} m² with 10 mm steps")
assert math.isclose(area, area_fine, rel_tol=0.03), f"{area:.2f} vs {area_fine:.2f}"

# Test 49: the number in the report. This SHOULD fail when you change the carriage mass,
#          T_MIN or the margins: check the new area, then update 3.29 here and in the report
assert math.isclose(area, 3.29, abs_tol=0.02), f"area is now {area:.2f} m², report says 3.29"

print("All is_drawable tests passed")
