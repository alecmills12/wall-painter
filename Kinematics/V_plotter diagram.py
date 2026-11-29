"""
V-plotter layout (front view of wall, not to scale)

  (0, 0)                                          (D, 0)
  [M1] ============================================ [M2]
    \                                              /
     \                                            /
      \  L1                                  L2  /
       \                                        /
        \                                      /
         \                                    /
          \                                  /
           \                                /
            \                              /
             \___________ (x, y) _________/
                        [ PEN ]
                           |
                       (gondola)

  +-----------------------------------------------------+  <- top skirting
  |                                                     |
  |              drawing area 3100 x 1880 mm            |
  |                                                     |
  +-----------------------------------------------------+  <- bottom skirting

  Coordinate frame:
    origin  = Motor 1 pulley (top-left)
    +x      = right, towards Motor 2
    +y      = down the wall
    D       = horizontal distance between pulleys (3100 mm)

  Cable lengths (inverse kinematics):
    L1 = sqrt(x^2 + y^2)
    L2 = sqrt((D - x)^2 + y^2)
"""
