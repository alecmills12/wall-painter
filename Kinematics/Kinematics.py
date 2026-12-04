import math
import numpy as np


# Drawing area width (m)
AREA_W = 3.1


def motor_positions(m, h):
    """Return the two pulley centres as ((x1, y1), (x2, y2)).
    m: motor offset outboard of the drawing area (m)
    h: motor height above the drawing area (m)
    Frame: origin at the top-left corner, x right, y DOWN.
    """
    x1 = -m
    y1 = -h
    x2 = m + AREA_W
    y2 = -h

    return (x1, y1), (x2, y2)


def ik_point(x, y, m, h):
    """Inverse kinematics, point model (A.1.2).
    Takes a carriage position (x, y) in metres.
    Returns the belt lengths (L1, L2) in metres.
    """
    (x1, y1), (x2, y2) = motor_positions(m, h)
    return np.hypot(x - x1, y - y1), np.hypot(x - x2, y - y2)


def fk_point(L1, L2, m, h):
    """Forward kinematics, point model (A.1.3).
    Takes the belt lengths (L1, L2) in metres.
    Returns the carriage position (x, y) in metres, in the drawing-area frame.

    The maths (in the MOTOR frame: origin at left pulley, x right, y down):
        D  = distance between pulleys = AREA_W + 2m
        circle 1:  u^2 + v^2         = L1^2
        circle 2:  (u - D)^2 + v^2   = L2^2
        subtract:  u = (L1^2 - L2^2 + D^2) / (2D)
        back-sub:  v = sqrt(L1^2 - u^2)        (take the + root: carriage hangs BELOW)
    Then shift back to the drawing-area frame:  x = u - m,  y = v - h
    """

    d = AREA_W + 2 * m
    u = (L1**2 - L2**2 + d**2) / (d * 2)
    v = np.sqrt(L1**2 - u**2)
    x = u - m
    y = v - h
    return (x, y)


def jacobian_point(x, y, m, h):
    """Jacobian of the point-model IK (A.1.4).
    Takes a carriage position (x, y) in metres.
    Returns a 2x2 numpy array:
        [[dL1/dx, dL1/dy],
         [dL2/dx, dL2/dy]]

    The maths: L1 = sqrt((x - x1)^2 + (y - y1)^2), so differentiating,
        dL1/dx = (x - x1) / L1
        dL1/dy = (y - y1) / L1
    and the same for L2 with (x2, y2).
    Each row is the UNIT VECTOR from that motor to the carriage.
    """
    # TODO step 3a: get the two pulley positions
    (x1, y1), (x2, y2) = motor_positions(m, h)
    # TODO step 3b: get the two belt lengths at (x, y)
    L1, L2 = ik_point(x, y, m, h)
    # TODO step 3c: build and return the 2x2 array
    dL1_dx = (x - x1) / L1
    dL1_dy = (y - y1) / L1
    dL2_dx = (x - x2) / L2
    dL2_dy = (y - y2) / L2

    Jacobian = np.array([[dL1_dx, dL1_dy], [dL2_dx, dL2_dy]])

    return Jacobian


# Belt per microstep (m): 20-tooth GT2 pulley = 40 mm of belt per rev, 200 steps x 16 microsteps
BELT_PER_REV = 0.040
MICROSTEPS_PER_REV = 200 * 16
DELTA = BELT_PER_REV / MICROSTEPS_PER_REV  # 0.0125 mm = 1.25e-5 m


def length_to_steps(L, L_home):
    """Belt length -> motor position in microsteps (4.1.4).
    L: belt length (m). L_home: belt length at the homing position (m).
    Returns the whole number of microsteps from home (positive = belt paid out).
    Works on single numbers or numpy arrays.
    """
    N = np.rint((L - L_home) / DELTA)
    return N.astype(int) if isinstance(N, np.ndarray) else int(N)


def steps_to_length(N, L_home):
    """Microsteps from home -> belt length (m). The inverse of length_to_steps."""
    return L_home + N * DELTA
