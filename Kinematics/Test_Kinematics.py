import math
import numpy as np

from Kinematics import fk_point, ik_point, motor_positions, jacobian_point, AREA_W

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
