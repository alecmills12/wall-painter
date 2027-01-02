"""
hatch.py - turn a picture into cross-hatching the wall robot can draw.

Light areas get no lines. A bit darker gets one set of lines. Darker again gets a second
set going the other way, then a third, then a fourth.

picture -> lay straight lines across it -> keep only the parts where it's dark enough
        -> those parts are strokes -> move them onto the wall -> write the G-code file

It borrows load_picture, to_wall and the wall settings from your dots.py.
Do the TODOs in order. Each one has a test at the bottom of the file.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import dots                              # your dots.py
from is_drawable import is_drawable

# ------------------------------------------------------------ settings
PICTURE = "Starry Night.jpg"
HEIGHT_MM = 1500
SPACING = 8.0                # mm between lines
PEN_MM = 2.0       # how thick the pen draws. Measure a real line!
SHORTEST = 8.0               # mm, skip strokes shorter than this
DRAW_SPEED = 1500            # mm/min with the pen down

# (how dark it has to be, angle of the lines in degrees)]
LAYERS = [(0.12, 45), (0.40, -45), (0.65, 0), (0.85, 90)]


# ------------------------------------------------------------ done for you
def line_points(offset, angle, dark):
    """Points 1 mm apart along one straight line across the picture.

    offset = how far the line is from the middle of the picture (mm).
    Returns an (n, 2) array: across, down. Same as the dots in dots.py.
    """
    rows, cols = dark.shape
    a = np.radians(angle)
    reach = np.hypot(rows, cols) / 2
    s = np.arange(-reach, reach, 1.0)
    across = cols / 2 + s * np.cos(a) - offset * np.sin(a)
    down = rows / 2 + s * np.sin(a) + offset * np.cos(a)
    inside = (across >= 0) & (across < cols) & (down >= 0) & (down < rows)
    return np.column_stack((across[inside], down[inside]))


# ------------------------------------------------------------ TODO 1
def darkness_at(points, dark):
    """How dark is the picture at each point? Returns one number per point.

    HINT: across = first column of points, down = second column (you did this in to_wall)
          the picture is a grid, so you need whole numbers: .astype(int)
          look up lots of boxes at once:  dark[which rows, which columns]
          which one is the row, across or down?
    """

    across = points[:,0].astype(int)
    down = points[:,1].astype(int)

    return dark[down, across]

# ------------------------------------------------------------ TODO 2
def find_strokes(points, is_dark):
    """Walk along the line. Pen down where it's dark, pen up where it isn't.

    points  = the points along one line
    is_dark = True or False for each point
    Returns a list of strokes. Each stroke is (first point, last point).

    HINT: strokes = [] and start = None            (None = the pen is up)
          for i in range(len(points)):
              if it's dark here and the pen is up:       start = i
              if it's NOT dark here and the pen is down: the stroke ended at i - 1.
                                                         save it, then lift the pen
          after the loop: if the pen is still down, save the last stroke too
          to save one: strokes.append((points[start], points[end]))
          to check the pen: start is None   /   start is not None
    """
    
    strokes = []
    start = None

    for i in range(len(points)):
        if is_dark[i] and start is None:
            start = i
        elif not is_dark[i] and start is not None:
            end = i -1
            strokes.append((points[start], points[end]))
            start = None

    if start is not None:
        strokes.append((points[start], points[-1]))


    return strokes
# ------------------------------------------------------------ TODO 3
def hatch(dark):
    """Every stroke in the whole picture, as one list.

    HINT: reach = np.hypot(*dark.shape) / 2         (half the diagonal, so lines cover it all)
          for level, angle in LAYERS:
              for offset in np.arange(-reach, reach, SPACING):
                  points = ...                      use line_points
                  if len(points) == 0: continue     (this line missed the picture)
                  is_dark = ...                     use darkness_at, and compare it with level
                  add the strokes from find_strokes to your list
          to add a whole list to a list use  all_strokes.extend(...)  not append
    """
    all_strokes = []
    reach = np.hypot(*dark.shape)/2     # * unpack dark (down, across)

    for level, angle in LAYERS:
        for offset in np.arange(-reach, reach, SPACING):
            points = line_points(offset,angle, dark)
            if len(points) == 0:
                continue

            is_dark = darkness_at(points, dark) > level
            strokes = find_strokes (points, is_dark)
            all_strokes.extend(strokes)

    return all_strokes


# ------------------------------------------------------------ done for you
def length(stroke):
    a, b = stroke
    return np.hypot(b[0] - a[0], b[1] - a[1])


def to_wall_and_check(strokes, dark):
    """Drop the tiny strokes, move the rest onto the wall, drop any the robot can't reach."""
    good = []
    for stroke in strokes:
        if length(stroke) < SHORTEST:
            continue
        a, b = dots.to_wall(np.array(stroke), dark)
        if is_drawable(*a) and is_drawable(*b):
            good.append((a, b))
    return good


def shorten_travel(strokes):
    """Start each stroke from whichever end is closer, and do the nearest strokes first.
    Only looks at the next 200, so it stays quick."""
    left = list(strokes)
    here = np.array([dots.HOME_X, dots.HOME_Z])
    order = []
    while left:
        ends = np.array(left[:200])                       # (n, 2 ends, x and z)
        gap = np.hypot(ends[:, :, 0] - here[0], ends[:, :, 1] - here[1])
        i, end = np.unravel_index(gap.argmin(), gap.shape)
        a, b = left.pop(i)
        if end == 1:
            a, b = b, a
        order.append((a, b))
        here = b
    return order


# ------------------------------------------------------------ TODO 4
def write_gcode(strokes, filename):
    """Write the file the robot runs.

    HINT: nearly the same as write_gcode in dots.py, but the pen stays down while it moves.
          for a, b in strokes:                     a = start, b = end, both are (x, z)
              go to a        G1 X.. Y.. F{dots.TRAVEL_SPEED}
              pen down       G1 Z{dots.PEN_DOWN} F{dots.PEN_SPEED}
              go to b        G1 X.. Y.. F{DRAW_SPEED}
              pen up         G1 Z{dots.PEN_UP} F{dots.PEN_SPEED}
          WALL to ROBOT: take away dots.HOME_X and dots.HOME_Z, same as before
          a[0] is its x and a[1] is its z
    """
    with open(filename, "w") as f:
        f.write("G21 G90 G94\n")
        f.write(f"G1 Z{dots.PEN_UP} F{dots.PEN_SPEED}\n")

        for a , b in strokes:
            rx = a[0] - dots.HOME_X
            ry = a[1] - dots.HOME_Z
            f.write(f"G1 X{rx:.2f} Y{ry:.2f} F{dots.TRAVEL_SPEED}\n")

            rx = b[0] - dots.HOME_X
            ry = b[1] - dots.HOME_Z
            f.write(f"G1 X{rx:.2f} Y{ry:.2f} F{DRAW_SPEED}\n")
            f.write(f"G1 Z{dots.PEN_UP} F{dots.PEN_SPEED}\n")

        
        f.write(f"G1 X0 Y0 F{dots.TRAVEL_SPEED}\n")



# ------------------------------------------------------------ done for you
def minutes(strokes):
    """Roughly how long it takes. 0.4 s per stroke for the pen going down and up."""
    draw = sum(length(s) for s in strokes)
    travel = sum(np.hypot(*(strokes[i + 1][0] - strokes[i][1])) for i in range(len(strokes) - 1))
    return draw / DRAW_SPEED + travel / dots.TRAVEL_SPEED + len(strokes) * 0.4 / 60


def preview(strokes):
    """Draw the strokes at the pen's real thickness."""
    from matplotlib.collections import LineCollection
    ends = np.array(strokes)
    low, high = ends.min(axis=(0, 1)) - 10, ends.max(axis=(0, 1)) + 10
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.set_aspect("equal")
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_xlabel("x on the wall (mm)")
    ax.set_ylabel("z on the wall (mm)")
    ax.set_title(f"{len(strokes)} strokes, about {minutes(strokes):.0f} minutes")
    fig.canvas.draw()
    points_per_mm = ax.get_window_extent().width / fig.dpi * 72 / (high[0] - low[0])
    ax.add_collection(LineCollection(ends, colors="black", linewidths=PEN_MM * points_per_mm))
    fig.savefig("hatch_preview.png", dpi=150)
    plt.show()


# ------------------------------------------------------------ tests: uncomment as you go
if __name__ == "__main__":

    # --- TODO 1: a 3 tall x 4 wide picture, dark only at row 2, column 1
   # small = np.zeros((3, 4))
   # small[2, 1] = 1.0
    #assert np.allclose(darkness_at(np.array([[1.5, 2.5], [2.5, 1.5]]), small), [1, 0])
    #print("TODO 1 passed")

    # --- TODO 2: dark, dark, light, dark = two strokes
    #line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    #s = find_strokes(line, [True, True, False, True])
   # assert np.allclose(s, [[[0, 0], [1, 0]], [[3, 0], [3, 0]]])
   # assert find_strokes(line, [False, False, False, False]) == []
    #print("TODO 2 passed")

    #3: a white picture needs no strokes, a black one needs plenty
   # assert hatch(np.zeros((60, 60))) == []
   # n = len(hatch(np.ones((60, 60))))
   # assert n == 96, f"expected 96, got {n}"
   # print("TODO 3 passed")

    # --- all together, once TODO 4 is done
    dark = gaussian_filter(dots.load_picture(PICTURE, HEIGHT_MM), 1.5)     # smooth out the specks
    strokes = shorten_travel(to_wall_and_check(hatch(dark), dark))
    print(f"{len(strokes)} strokes, about {minutes(strokes):.0f} minutes")
    write_gcode(strokes, "hatch.nc")
    preview(strokes)
    print("done")
