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
