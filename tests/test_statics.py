import math
import sys
from pathlib import Path

import numpy as np

# Let this file find params.py, kinematics.py and statics.py in the folder above tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from params import AREA_W
from kinematics import ik_point, jacobian_point
from statics import tensions

# ---------------------------------------------------------------- step 5: tensions (4.2)
M, H, MASS = 0.5, 0.7, 0.5          # outboard layout, 0.5 kg carriage
W = MASS * 9.81

# Test 16: on the centre line both belts carry the same tension
T1, T2 = tensions(AREA_W / 2, 1.0, M, H, MASS)
assert math.isclose(T1, T2, rel_tol=1e-12), f"centre line not symmetric: {T1}, {T2}"

# Test 17: hand calculation at the centre: each belt holds half the weight vertically
#          T = W / (2 sin(theta)), where sin(theta) = vertical drop / belt length
L1, _ = ik_point(AREA_W / 2, 1.0, M, H)
T_hand = W / (2 * (1.0 + H) / L1)
assert math.isclose(T1, T_hand, rel_tol=1e-9), f"{T1} vs hand calc {T_hand}"

# Test 18: forces balance at any point (vertical parts sum to W, horizontal parts cancel)
for px, py in [(0.3, 0.2), (1.0, 1.0), (2.8, 1.7)]:
    T1, T2 = tensions(px, py, M, H, MASS)
    J = jacobian_point(px, py, M, H)
    net = -T1 * J[0] - T2 * J[1] + np.array([0, W])
    assert np.allclose(net, 0, atol=1e-9), f"forces don't balance at {(px, py)}: {net}"

print("All step 5 tests passed")