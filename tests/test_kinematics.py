import math
import sys
from pathlib import Path

import numpy as np

# Let this file find params.py and kinematics.py in the folder above tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from params import AREA_W, DELTA
from kinematics import (
    fk_point,
    ik_point,
    motor_positions,
    jacobian_point,
    length_to_steps,
    steps_to_length,
)

# Test 1: motor positions for the corner layout
(x1, y1), (x2, y2) = motor_positions(0, 0.5)
assert (x1, y1) == (0, -0.5), f"left motor wrong: {(x1, y1)}"
assert (x2, y2) == (3.1, -0.5), f"right motor wrong: {(x2, y2)}"

# Test 2: the worked example from the report
L1, L2 = ik_point(1.0, 0.8, 0, 0.5)
assert math.isclose(L1, 1.6401, abs_tol=1e-4), f"L1 = {L1}"
assert math.isclose(L2, 2.4698, abs_tol=1e-4), f"L2 = {L2}"

# Test 3: at the centre line both belts must be equal
L1, L2 = ik_point(1.55, 0.94, 0, 0.5)
assert math.isclose(L1, L2), f"not symmetric: {L1} vs {L2}"

print("All step 1 tests passed")

# ---------------------------------------------------------------- step 2: forward kinematics
# Test 4: the worked example run backwards
x, y = fk_point(1.6401219, 2.4698178, 0, 0.5)
assert math.isclose(x, 1.0, abs_tol=1e-4), f"x = {x}"
assert math.isclose(y, 0.8, abs_tol=1e-4), f"y = {y}"

# Test 5: equal belts must put the carriage on the centre line
x, y = fk_point(2.0, 2.0, 0.1, 0.3)
assert math.isclose(x, 1.55), f"not on centre line: x = {x}"

# Test 6: round trip IK -> FK must return the start point (try a few, with an offset m)
for px, py in [(0.0, 0.0), (0.3, 1.5), (2.9, 0.2), (1.55, 1.88)]:
    L1, L2 = ik_point(px, py, 0.2, 0.4)
    x, y = fk_point(L1, L2, 0.2, 0.4)
    assert math.isclose(x, px, abs_tol=1e-9) and math.isclose(y, py, abs_tol=1e-9), (
        f"round trip failed at {(px, py)}: got {(x, y)}"
    )

print("All step 2 tests passed")


# Test 7: Jacobian matrix prints
# ---------------------------------------------------------------- step 3: Jacobian
M, H = 0.5, 0.7  # outboard layout
POINTS = [(1.0, 1.0), (0.2, 0.3), (2.9, 1.8), (1.55, 0.94)]

# Test 7: each row of J must be a unit vector (length 1)
for px, py in POINTS:
    J = jacobian_point(px, py, M, H)
    len_row0 = np.linalg.norm(J[0])
    len_row1 = np.linalg.norm(J[1])
    assert math.isclose(len_row0, 1.0, abs_tol=1e-12), (
        f"row 0 at {(px, py)} has length {len_row0}"
    )
    assert math.isclose(len_row1, 1.0, abs_tol=1e-12), (
        f"row 1 at {(px, py)} has length {len_row1}"
    )

# Test 8: J must match a finite-difference estimate
e = 1e-7  # nudge size (m)
for px, py in POINTS:
    J = jacobian_point(px, py, M, H)

    L1_xp, L2_xp = ik_point(px + e, py, M, H)
    L1_xm, L2_xm = ik_point(px - e, py, M, H)
    L1_yp, L2_yp = ik_point(px, py + e, M, H)
    L1_ym, L2_ym = ik_point(px, py - e, M, H)

    J_num = np.array(
        [
            [(L1_xp - L1_xm) / (2 * e), (L1_yp - L1_ym) / (2 * e)],
            [(L2_xp - L2_xm) / (2 * e), (L2_yp - L2_ym) / (2 * e)],
        ]
    )

    assert np.allclose(J, J_num, atol=1e-6), (
        f"Jacobian mismatch at {(px, py)}:\n{J}\nvs numeric\n{J_num}"
    )

# Test 9: on the centre line the two rows mirror each other
for py in (0.2, 0.94, 1.8):
    J = jacobian_point(AREA_W / 2, py, M, H)
    assert math.isclose(J[0, 0], -J[1, 0], abs_tol=1e-12), (
        f"x parts not opposite at y={py}: {J[:, 0]}"
    )
    assert math.isclose(J[0, 1], J[1, 1], abs_tol=1e-12), (
        f"y parts not equal at y={py}: {J[:, 1]}"
    )

print("All step 3 tests passed")


# ---------------------------------------------------------------- step 4: steps
# Test 10: one full pulley revolution of belt = 3200 microsteps
assert length_to_steps(1.000 + 0.040, 1.000) == 3200, (
    "one rev should be 3200 microsteps"
)

# Test 11: shortening the belt gives negative steps
assert length_to_steps(1.000 - 0.040, 1.000) == -3200, "reeling in should be negative"

# Test 12: rounding to the nearest whole microstep
assert length_to_steps(1.000 + 0.4 * DELTA, 1.000) == 0, (
    "0.4 of a step should round down"
)
assert length_to_steps(1.000 + 0.6 * DELTA, 1.000) == 1, "0.6 of a step should round up"

# Test 13: round trip, error never more than half a microstep
for L in (0.8, 1.234567, 2.5, 3.9):
    N = length_to_steps(L, 2.0)
    err = abs(steps_to_length(N, 2.0) - L)
    assert err <= DELTA / 2 + 1e-12, f"round-trip error {err} at L={L}"

# Test 14: full chain, target point -> belt lengths -> steps -> belt lengths -> point
M, H = 0.5, 0.7
home = (AREA_W / 2, 0.94)
L1_home, L2_home = ik_point(*home, M, H)
for px, py in [(0.3, 0.2), (1.0, 1.0), (2.8, 1.7)]:
    L1, L2 = ik_point(px, py, M, H)
    N1, N2 = length_to_steps(L1, L1_home), length_to_steps(L2, L2_home)
    x, y = fk_point(steps_to_length(N1, L1_home), steps_to_length(N2, L2_home), M, H)
    err_mm = math.hypot(x - px, y - py) * 1000
    print(f"  {(px, py)}: {N1:>7} / {N2:>7} steps, position error {err_mm:.4f} mm")
    assert err_mm < 0.1, f"quantisation error too big at {(px, py)}: {err_mm:.4f} mm"

# Test 15: works on arrays too (needed for the 4.2 grid)
N = length_to_steps(np.array([1.000, 1.040, 0.960]), 1.000)
assert list(N) == [0, 3200, -3200], f"array version wrong: {N}"

print("All step 4 tests passed")
