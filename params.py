"""All the project numbers in one place (should match Table 11 in the report).

Change a value here and every analysis, test and figure picks it up.
Units: metres, kilograms, newtons, seconds unless noted.
"""

# ---------------------------------------------------------------- drawing area
AREA_W = 3.1  # drawing area width (m)
AREA_H = 1.88  # drawing area height (m)

# ---------------------------------------------------------------- carriage
MASS = 0.5  # carriage mass (kg)
G = 9.81  # gravity (m/s^2)

# ---------------------------------------------------------------- drive
# 20-tooth GT2 pulley = 40 mm of belt per rev, 200 steps x 16 microsteps
BELT_PER_REV = 0.040  # belt per pulley revolution (m)
MICROSTEPS_PER_REV = 200 * 16
DELTA = BELT_PER_REV / MICROSTEPS_PER_REV  # belt per microstep: 1.25e-5 m = 0.0125 mm

# ---------------------------------------------------------------- belt (for 4.2)
EA_BELT = 18_900  # axial stiffness, 6 mm GT2 (N per unit strain)
T_MIN, T_MAX = 0.25, 1.5  # usable tension band, in multiples of the carriage weight

# ---------------------------------------------------------------- motor layouts
# (m, h): motor offset outboard of the area, motor height above the area (m)
LAYOUTS = {
    "Corners": (0.0, 0.5),
    "Outboard": (0.5, 0.7),
}
