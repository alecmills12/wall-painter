"""Statics for the wall drawing robot (Section 4.2).

Forces on the carriage when it is hanging still: belt tensions,
and later belt stretch and counterweight sizing.

Frame: origin at the top-left of the drawing area, x right, y DOWN,
so gravity acts in the +y direction.
"""
import numpy as np

from kinematics import jacobian_point

G = 9.81  # m/s^2


def tensions(x, y, m, h, mass):
    """Static belt tensions (T1, T2) in newtons at carriage position (x, y).

    The maths (force balance on the carriage):
        T1 * u1 + T2 * u2 + [0, W] = 0
    where u1, u2 are unit vectors from the carriage TOWARDS each motor,
    and W = mass * g acts downward (+y).

    Each row of the Jacobian is the unit vector from the motor TO the carriage,
    i.e. u_i = -J[i], so the balance becomes:
        J^T @ [T1, T2] = [0, W]

    A negative tension means that belt would have to push: the point can't be held.
    """
    W = G * mass # weight of vehicle
    J = jacobian_point(x,y,m,h)
    rhs = np.array([0,W])
    Tension = np.linalg.solve(J.T,rhs)  
    return Tension[0], Tension[1]