"""
settings_test.py - draw the same picture with every mix of dot size and ink.

Makes settings_test.png: one row per dot size, one column per MAX_INK.
Nothing moves on the robot. It only makes a picture (and G-code if you ask for it).

Run it with:  python settings_test.py
"""
import matplotlib.pyplot as plt

import dots                         # your dots.py

# ------------------------------------------------------------ settings
DOT_SIZES = [1, 2, 5]               # mm
INKS = [0.1, 0.5, 0.8]              # MAX_INK values
HEIGHT_MM = 600                     # how tall the picture would be on the wall
SECONDS_PER_DOT = 0.45
SAVE_GCODE = False                  # True = also save one .nc file for each mix

# ------------------------------------------------------------ the page
# A3 page, 297 x 420 mm. 25.4 mm in an inch, 72 points in an inch.
dark = dots.load_picture(dots.PICTURE, HEIGHT_MM)
rows, cols = dark.shape

fig, axes = plt.subplots(len(DOT_SIZES), len(INKS), figsize=(297 / 25.4, 420 / 25.4))
fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.02, wspace=0.05, hspace=0.16)
fig.suptitle(f"Dot size and ink test, {cols} x {rows} mm on the wall", fontsize=16)

# ------------------------------------------------------------ try every mix
for r in range(len(DOT_SIZES)):
    for c in range(len(INKS)):
        dots.DOT_MM = DOT_SIZES[r]          # change the settings inside dots.py
        dots.MAX_INK = INKS[c]

        n = dots.how_many_dots(dark)
        points = dots.spread(dots.scatter(dark, n), dark)
        hours = n * SECONDS_PER_DOT / 3600
        label = f"{DOT_SIZES[r]} mm dots, ink {INKS[c]}"
        print(f"{label}: {n} dots, about {hours:.1f} hours")

        ax = axes[r, c]
        ax.set_xlim(0, cols)
        ax.set_ylim(rows, 0)                # 0 at the top, because row 0 is the top
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{label}\n{n:,} dots, about {hours:.1f} h", fontsize=11)

        # draw each dot at its true size compared with the picture
        fig.canvas.draw()
        points_per_mm = ax.get_window_extent().width / fig.dpi * 72 / cols
        size = (DOT_SIZES[r] * points_per_mm) ** 2
        ax.scatter(points[:, 0], points[:, 1], s=size, c="black", linewidths=0)

        if SAVE_GCODE:
            wall = dots.put_in_order(dots.keep_drawable(dots.to_wall(points, dark)))
            dots.write_gcode(wall, f"test_{DOT_SIZES[r]}mm_ink{INKS[c]}.nc")

fig.savefig("settings_test.png", dpi=300)
print("saved settings_test.png")
