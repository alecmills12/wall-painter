import math
import sys
from pathlib import Path

import numpy as np

# Let this file find params.py, kinematics.py and statics.py in the folder above tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from params import AREA_W
from kinematics import ik_point, jacobian_point
from statics import tensions
from Analysis import belt_length_range, counterweight_travel, make_grid, usable_mask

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

from statics import EA, belt_stretch, stretch_error

# ---------------------------------------------------------------- step 7: belt stretch (4.2.3)
HOME = (AREA_W / 2, 0.94)

# Test 19: Hooke's law hand calc: 10 N on 2 m of belt
assert math.isclose(belt_stretch(10.0, 2.0), 10.0 * 2.0 / 18.9e3), "Hooke's law wrong"

# Test 20: no tension, no stretch
assert belt_stretch(0.0, 2.5) == 0.0, "zero tension should give zero stretch"

# Test 21: at home the error is zero by definition (stretch is built into the zero)
dp = stretch_error(*HOME, M, H, MASS, HOME)
assert np.allclose(dp, 0, atol=1e-15), f"error at home should be zero, got {dp}"

# Test 22: a stiffer belt gives a smaller error (10x stiffer -> 10x smaller)
dp1 = stretch_error(1.0, 0.3, M, H, MASS, HOME)
dp10 = stretch_error(1.0, 0.3, M, H, MASS, HOME, ea=10 * EA)
assert np.allclose(dp10, dp1 / 10, rtol=1e-9), "error should scale with 1/EA"

# Test 23: worst case over the usable area, printed for the report
X, Y = np.meshgrid(np.linspace(0, AREA_W, 100), np.linspace(0, 1.88, 60))
worst, where = 0.0, None
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        T1, T2 = tensions(X[i, j], Y[i, j], M, H, MASS)
        if min(T1, T2) < 0.25 * W or max(T1, T2) > 1.5 * W:
            continue                          # outside the usable band, skip
        err = np.linalg.norm(stretch_error(X[i, j], Y[i, j], M, H, MASS, HOME))
        if err > worst:
            worst, where = err, (round(X[i, j], 2), round(Y[i, j], 2))
print(f"  worst stretch error in usable area: {worst * 1000:.3f} mm at {where}")
assert worst < 0.002, "stretch error exceeds R2 (±2 mm)"

print("All step 7 tests passed")

from statics import PULLEY_R, best_counterweight, motor_torque

# ---------------------------------------------------------------- step 8: counterweights (4.2.4)
# Test 24: hand calc, tensions between 2 N and 6 N -> counterweight weighs 4 N
m_cw = best_counterweight(np.array([2.0, 3.5, 6.0]))
assert math.isclose(m_cw * 9.81, 4.0), f"counterweight weight should be 4 N, got {m_cw * 9.81}"

# Test 25: a perfect counterweight means zero torque
assert math.isclose(motor_torque(4.0, 4.0 / 9.81), 0.0, abs_tol=1e-12), "balanced should be zero torque"

# Test 26: torque sign: belt tension above counterweight -> positive torque
assert motor_torque(6.0, 4.0 / 9.81) > 0 and motor_torque(2.0, 4.0 / 9.81) < 0, "sign wrong"

# Test 27: over the real usable area, the counterweight halves the worst torque
X, Y = np.meshgrid(np.linspace(0, AREA_W, 100), np.linspace(0, 1.88, 60))
all_T = []
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        T1, T2 = tensions(X[i, j], Y[i, j], M, H, MASS)
        if min(T1, T2) >= 0.25 * W and max(T1, T2) <= 1.5 * W:
            all_T += [T1, T2]
all_T = np.array(all_T)
m_cw = best_counterweight(all_T)
worst_no_cw = np.max(all_T) * PULLEY_R
worst_cw = np.max(np.abs(motor_torque(all_T, m_cw)))
print(f"  best counterweight: {m_cw * 1000:.0f} g each")
print(f"  worst motor torque: {worst_no_cw * 1000:.1f} mN m without, {worst_cw * 1000:.1f} mN m with")
assert worst_cw < worst_no_cw, "counterweight should reduce the worst torque"

print("All step 8 tests passed")

from statics import DETENT_TORQUE, holding_margin, holds

# ---------------------------------------------------------------- step 9: usable mask
X, Y = make_grid()
mask = usable_mask(X, Y, M, H, MASS)
# Test 28: same answer as the 4.2 figure for the outboard layout
assert math.isclose(mask.mean() * 100, 97.9, abs_tol=0.1), f"usable % = {mask.mean() * 100:.1f}"
# Test 29: the corner layout too
assert math.isclose(usable_mask(X, Y, 0.0, 0.5, MASS).mean() * 100, 75.6, abs_tol=0.1)

# ---------------------------------------------------------------- step 10: holding torque (4.2.5)
# Test 30: hand checks
assert math.isclose(holding_margin(0.010, 0.020), 2.0), "20 vs 10 should be 2x"
assert math.isclose(holding_margin(-0.010, 0.020), 2.0), "sign of torque shouldn't matter"
assert holds(0.010, 0.020) and not holds(0.010, 0.012), "1.5 safety factor check wrong"

# Report value (only once you've filled in DETENT_TORQUE)
if DETENT_TORQUE is not None:
    worst = 0.0194   # N m, from step 8 (replace with the variable if you keep it)
    print(f"  detent margin: {holding_margin(worst, DETENT_TORQUE):.2f}x, "
          f"holds with SF {1.5}: {holds(worst, DETENT_TORQUE)}")

# ---------------------------------------------------------------- step 11: counterweight travel (4.2.6)
L1_min, L1_max, L2_min, L2_max = belt_length_range(X, Y, mask, M, H)
# Test 31: by symmetry both belts cover the same range
assert math.isclose(L1_min, L2_min, rel_tol=1e-9) and math.isclose(L1_max, L2_max, rel_tol=1e-9)
# Test 32: hand check of travel
assert math.isclose(counterweight_travel(1.0, 3.5), 2.5)
travel = counterweight_travel(L1_min, L1_max)
print(f"  belt length {L1_min:.2f} to {L1_max:.2f} m, counterweight travel {travel:.2f} m")

print("All steps 9-11 tests passed")