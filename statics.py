"""Statics for the wall drawing robot (Section 4.2).

Forces on the carriage when it is hanging still: belt tensions,
and later belt stretch and counterweight sizing.

Frame: origin at the top-left of the drawing area, x right, y DOWN,
so gravity acts in the +y direction.
"""
import numpy as np
from kinematics import jacobian_point, ik_point
import math


PULLEY_R = 20 * 0.002 / (2 * math.pi)   # 20T GT2 pulley radius, ~6.37 mm
G = 9.81  # m/s^2
EA = 18.9e3   # belt stiffness, N per unit strain (Table 11 / Appendix B.6)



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

def belt_stretch(T, L, ea=EA):
    """Stretch of one belt (m) under tension T (N) with length L (m).  dL = T * L / EA"""
    delta_L = (T*L/ea)  # hooks law
    return delta_L


def stretch_error(x, y, m, h, mass, home, ea=EA):
    """Carriage position error (m) caused by belt stretch at (x, y), relative to home.
    home: (x, y) of the homing position. Returns the error vector (dx, dy) in metres.
    """
    T1, T2 = tensions(x,y,m,h,mass)
    L1, L2 = ik_point(x,y,m,h)

    T1_h, T2_h = tensions(*home,m,h,mass)
    L1_h , L2_h = ik_point(*home,m,h)

    dL = np.array([belt_stretch(T1,L1,ea),
                    belt_stretch(T2,L2,ea)])
    dL_h = np.array([belt_stretch(T1_h,L1_h,ea),
                        belt_stretch(T2_h,L2_h,ea)])
    dL_error = dL - dL_h
    J = jacobian_point(x,y,m,h)
    dp = np.linalg.solve(J,dL_error)
    return dp 



def best_counterweight(T_values):
    """Counterweight mass (kg) that minimises the worst-case motor torque.
    T_values: every belt tension (N) across the usable area (an array, both belts).
    """
    # TODO step 8a: find the smallest and largest tension in T_values
    #               hint: np.min, np.max
    T_lo = np.min(T_values)
    T_hi = np.max(T_values)
    T_average = (T_lo + T_hi)/2 

    counter_mass = T_average/G
    return counter_mass

def motor_torque(T, m_cw, r=PULLEY_R):
    """Torque (N m) the motor must hold: (T - counterweight weight) * pulley radius."""
    motor_T = (T- m_cw*G)*r
    return motor_T

DETENT_TORQUE = None   # N m, unpowered detent torque of YOUR motor (datasheet, or measure it)
                    # TODO: fill in. Typical NEMA 17: 0.015-0.030 N m
SAFETY_FACTOR = 1.5    # margin required to count as a pass (justify in the report)


def holding_margin(torque_needed, torque_available):
    """How many times over the motor can hold the load. > 1 holds, < 1 slips."""
    # TODO step 10a: one line, available divided by needed
    #                hint: use abs() on torque_needed, since torque can be negative
    hold_margin = abs(torque_available/torque_needed)
    return hold_margin

def holds(torque_needed, torque_available, sf=SAFETY_FACTOR):
    """True if the motor holds the load with the required safety factor."""
    # TODO step 10b: one line using holding_margin and sf
    return holding_margin(torque_needed, torque_available) >= sf
        