import math

from Kinematics import ik_point, motor_positions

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
