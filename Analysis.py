
"""Grid-based analysis across the drawing area (Sections 4.2-4.5)."""
import numpy as np

from kinematics import AREA_W
from statics import tensions

AREA_H = 1.88   # drawing area height (m)


def make_grid(n_x=100, n_y=60):
    """Return X, Y: 2D arrays of carriage positions covering the drawing area.
    X[i, j], Y[i, j] is one point on the wall.
    """
    xs=np.linspace(0,AREA_W,n_x)
    ys=np.linspace(0,AREA_H,n_y)

    X,Y = np.meshgrid(xs,ys)
    return X,Y
        

def tension_map(X, Y, m, h, mass):
    """Belt tensions at every grid point. Returns T1, T2 arrays, the same shape as X."""

    T1 = np.zeros_like(X)
    T2 = np.zeros_like(Y)
    for i in range(X.shape[0]):
        for j in range(Y.shape[1]):
            T1[i,j] , T2[i,j] = tensions(X[i,j], Y[i,j],m,h,mass)

    return T1,T2
            

        
# Test
X, Y = make_grid(5, 3)
T1, T2 = tension_map(X, Y, 0.5, 0.7, 0.5)
print(T1)
print("grid centre:", T1[1, 2], T2[1, 2])
print("direct:     ", tensions(1.55, 0.94, 0.5, 0.7, 0.5))
