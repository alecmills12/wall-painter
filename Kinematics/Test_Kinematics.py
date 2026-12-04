import math

from Kinematics import fk_point, ik_point, motor_positions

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
