"""
dots.py - turn a picture into dots the wall robot can draw.

picture -> how dark is each spot? -> scatter dots -> spread them out evenly
        -> move them onto the wall -> drop any the robot can't reach
        -> put them in a sensible order -> write the G-code file

Two frames:  WALL  = same as is_drawable.py. x right, z up, from the bottom-left corner.
             ROBOT = what FluidNC uses. (0, 0) is the home mark on the wall.

Needs:  python -m pip install numpy scipy pillow matplotlib
Do the TODOs in order. Each one has a test at the bottom of the file.
"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from is_drawable import is_drawable

# ------------------------------------------------------------ settings
PICTURE = "mona.jpg"        # put the picture in the same folder
HEIGHT_MM = 300.0           # how tall to draw it. Start small!
CENTRE_X = 1550.0           # where the middle of the picture goes on the wall
CENTRE_Z = 1000.0

DOT_MM = 2.0                # dot size. Measure a real one!
MAX_INK = 0.5               # the darkest areas are half covered in ink

HOME_X = 1550.0             # the home mark on the wall = robot (0, 0)
HOME_Z = 1550.0

PEN_DOWN = -5.0             # Z values from config.yaml
PEN_UP = 0.0
TRAVEL_SPEED = 3000         # mm/min
PEN_SPEED = 1500


# ------------------------------------------------------------ done for you
def load_picture(path, height_mm):
    """Grid of darkness: 0 = white, 1 = black. One box = 1 mm. Row 0 is the TOP."""
    img = Image.open(path).convert("L")                       # "L" = greyscale
    width_mm = height_mm * img.width / img.height
    img = img.resize((int(width_mm), int(height_mm)))
    grey = np.asarray(img) / 255.0                            # 0 = black, 1 = white
    low, high = np.percentile(grey, (1, 99))                  # stretch the contrast
    grey = np.clip((grey - low) / (high - low), 0, 1)
    return (1 - grey) ** 1.5


# ------------------------------------------------------------ TODO 1
def how_many_dots(dark):
    """How many dots does this picture need?

    HINT: total ink (mm²) = dark.sum() * MAX_INK      (each box is 1 mm²)
          area of one dot = pi * radius²              (DOT_MM is the DIAMETER)
          dots = total ink / area of one dot, as a whole number: int(...)
    """
    total_ink = dark.sum() * MAX_INK
    one_dot_area = np.pi * ((DOT_MM/2) **2)
    dots = total_ink/one_dot_area

    return int(dots) # cant return half a dot integers only

# ------------------------------------------------------------ done for you
def scatter(dark, n):
    """Throw n dots at the picture. Darker boxes get hit more often.

    Returns an (n, 2) array. Column 0 = across (mm), column 1 = DOWN from the top (mm).
    """
    rng = np.random.default_rng(1)                            # same "random" dots every time
    chance = dark.ravel() / dark.sum()
    box = rng.choice(dark.size, size=n, p=chance)
    down, across = np.divmod(box, dark.shape[1])
    return np.column_stack((across, down)) + rng.random((n, 2))


def spread(dots, dark, rounds=20):
    """Even the dots out. Every box "belongs" to its nearest dot, then each dot moves to
    the middle of its own boxes (dark boxes pull harder). Repeat. This is Lloyd's algorithm."""
    n = len(dots)
    rows, cols = dark.shape
    down, across = np.mgrid[0:rows, 0:cols] + 0.5
    boxes = np.column_stack((across.ravel(), down.ravel()))
    pull = dark.ravel() + 1e-6
    for _ in range(rounds):
        _, owner = cKDTree(dots).query(boxes)
        total = np.bincount(owner, pull, n)
        has = total > 0
        for k in (0, 1):
            dots[has, k] = np.bincount(owner, pull * boxes[:, k], n)[has] / total[has]
    return dots


# ------------------------------------------------------------ TODO 2
def to_wall(dots, dark):
    """Move the dots from the picture onto the wall. Returns an (n, 2) array of x, z.

    HINT: rows, cols = dark.shape        (the picture's height and width in mm)
          left edge on the wall = CENTRE_X - half the width
          top edge on the wall  = CENTRE_Z + half the height
          x = left edge + across
          z = top edge ??? down          (down the picture is DOWN the wall: + or - ?)
          put them back together with np.column_stack((x, z))
    """
    across = dots[:,0]
    down =dots[:,1]

    rows, cols = dark.shape
    left_edge_dist = CENTRE_X - (cols/2)
    top_edge_dist = CENTRE_Z + (rows/2)
    x = left_edge_dist + across
    z = top_edge_dist - down

    return np.column_stack((x,z))

# ------------------------------------------------------------ TODO 3
def keep_drawable(dots):
    """Throw away dots the robot can't reach.

    HINT: start with an empty list. Loop over the dots, and append the good ones.
              for x, z in dots:
          Finish with: return np.array(good)
    """
    # TODO
    good = []
    for x,y in dots:
        if is_drawable(x,y):
            good.append([x,y])
    return np.array(good)
        



# ------------------------------------------------------------ TODO 4
def put_in_order(dots, band=10.0):
    """Order the dots like mowing a lawn, from the BOTTOM of the wall up.

    HINT: cut the wall into flat strips, 'band' mm tall.
          Strip 0 goes left to right, strip 1 right to left, and so on.
              strip = (dots[:, 1] // band).astype(int)      which strip is each dot in?
          for s in np.unique(strip):                        lowest strip first
              row = dots[strip == s]                        the dots in this strip
              row = row[np.argsort(row[:, 0])]              sorted left to right
              if s is odd: row = row[::-1]                  flip it (odd: s % 2 == 1)
              append row to a list
          return np.vstack(the list)
    """
    z = dots[:,1]

    strips = (z // band).astype(int)

    rows = []
    for s in np.unique(strips):          # each strip number once, lowest first
        row = dots[strips == s]          # only the dots in this strip
        order = np.argsort(row[:,0])
        row = row[order]                       # sort left to right
        if s%2 != 0 :                          # is s odd?
            row = row[::-1]              # flip it
        rows.append(row)
    return np.vstack(rows)               # stack the strips back together
    


# ------------------------------------------------------------ TODO 5
def write_gcode(dots, filename):
    """Write the file the robot runs.

    HINT: for every dot, change WALL to ROBOT:  rx = x - HOME_X,  ry = z - HOME_Z
          then write three lines:
              G1 X.. Y.. F3000      go there, pen up
              G1 Z-5 F1500          pen down
              G1 Z0 F1500           pen up
          f"G1 X{rx:.2f} Y{ry:.2f} F{TRAVEL_SPEED}\\n"  makes the first one.
    """
    with open(filename, "w") as f:
        f.write("G21 G90 G94\n")                      # setup, once
        f.write(f"G1 Z{PEN_UP} F{PEN_SPEED}\n")       # pen up, once

        for x, z in dots:
            rx = x - HOME_X
            ry = z - HOME_Z
            f.write(f"G1 X{rx:.2f} Y{ry:.2f} F{TRAVEL_SPEED}\n")
            f.write(f"G1 Z{PEN_DOWN} F{PEN_SPEED}\n")       # pen down                                # pen down
            f.write(f"G1 Z{PEN_UP} F{PEN_SPEED}\n")       # pen down                                # pen down
                                                    
        f.write(f"G1 X0 Y0 F{TRAVEL_SPEED}\n")        # go home, once
# ------------------------------------------------------------ done for you
def distance(dots):
    """Total pen travel in metres."""
    return np.hypot(*np.diff(dots, axis=0).T).sum() / 1000


def preview(dots):
    
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.set_aspect("equal")
    ax.set_xlim(dots[:, 0].min() - 10, dots[:, 0].max() + 10)
    ax.set_ylim(dots[:, 1].min() - 10, dots[:, 1].max() + 10)
    ax.set_xlabel("x on the wall (mm)")
    ax.set_ylabel("z on the wall (mm)")
    ax.set_title(f"{len(dots)} dots")
    from matplotlib.collections import EllipseCollection
    ax.add_collection(EllipseCollection([DOT_MM] * len(dots), [DOT_MM] * len(dots), [0] * len(dots),
                                        units="x", offsets=dots, offset_transform=ax.transData, color="black"))
    fig.savefig("dots_preview.png", dpi=150)
    plt.show()


# ------------------------------------------------------------ tests: uncomment as you go
if __name__ == "__main__":

    # ---  1: an all-black 100 x 100 mm square needs about 1591 dots
    n = how_many_dots(np.ones((100, 100)))
    assert n == 1591, f"expected 1591, got {n}"
    print (" 1) how_may dots passed".upper()) 

    # ---  2: top-left of a 100 tall x 200 wide picture
    assert np.allclose(to_wall(np.array([[0.0, 0.0]]), np.ones((100, 200))), [[1450, 1050]])
    print(" 2) to_wall passed". upper())

    # ---  3: the second dot is out of reach
    assert len(keep_drawable(np.array([[1550.0, 1000.0], [200.0, 300.0]]))) == 1
    print(" 3) keep_drawable passed". upper())

    #  4: bottom strip left to right, next strip right to left
    test = np.array([[1.0, 15.0], [9.0, 15.0], [9.0, 5.0], [1.0, 5.0]])
    assert np.allclose(put_in_order(test), [[1, 5], [9, 5], [9, 15], [1, 15]])
    print(" 4) stripes passed". upper())


    # --- all together
    dark = load_picture(PICTURE, HEIGHT_MM)
    n = how_many_dots(dark)
    dots = spread(scatter(dark, n), dark)
    dots = keep_drawable(to_wall(dots, dark))
    print(f"{len(dots)} dots, {distance(dots):.0f} m of travel before ordering")
    dots = put_in_order(dots)
    print(f"{distance(dots):.0f} m after, about {len(dots) * 0.45 / 60:.0f} minutes")
    write_gcode(dots, "dots.nc")
    preview(dots)
    print("done")
