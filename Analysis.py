
"""Grid-based analysis across the drawing area (Sections 4.2-4.5)."""
import numpy as np

from kinematics import AREA_W, ik_point
from statics import tensions, G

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
            

    

def usable_mask(X, Y, m, h, mass, lo=0.25, hi=1.5):
    """True/False grid: True where both belt tensions are within lo*W to hi*W (Section 4.4)."""
    T1,T2 = tension_map(X,Y,m,h,mass)
    weight = mass * G

    T_min = np.minimum(T1, T2)
    T_max = np.maximum(T1,T2)
    mask = (T_min >= lo * weight) & (T_max <= hi *weight)
    return mask


def belt_length_range(X, Y, mask, m, h):
    """Shortest and longest length of each belt over the usable area.
    Returns (L1_min, L1_max, L2_min, L2_max) in metres.
    """
    # TODO step 11a: belt lengths over the whole grid
    #                hint: ik_point works on whole arrays, so ik_point(X, Y, m, h) gives two grids
    L1, L2 = ik_point(X,Y,m,h)
    L1_usable = L1[mask]
    L2_usable = L2[mask]

    L1_min = np.min(L1_usable)
    L1_max = np.max(L1_usable)
    L2_min = np.min(L2_usable)
    L2_max = np.max(L2_usable)

    return L1_min,L1_max, L2_min, L2_max 

def counterweight_travel(L_min, L_max):
    """Vertical distance the counterweight moves (m) = range of belt length."""
    # TODO step 11d: one line
    return L_max-L_min


if __name__ == "__main__":
    X, Y = make_grid(5, 3)
    T1, T2 = tension_map(X, Y, 0.5, 0.7, 0.5)
    print(T1)
    # ...rest of the check, indented