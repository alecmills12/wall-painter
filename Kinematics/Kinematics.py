import math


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
    # TODO: get the motor positions, then use Pythagoras for each belt
    pass
