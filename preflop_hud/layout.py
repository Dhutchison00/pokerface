"""Table layout calibration.

Every anchor is expressed relative to the bounding box of the green felt:
    u = (x - felt_x) / felt_w      v = (y - felt_y) / felt_h
so the layout survives window resizing and whatever rectangle you drag as the
capture region (as long as the whole table is inside it).

Seats are listed CLOCKWISE starting from the hero (bottom centre), which is
the direction the action moves in.  Measured from the ClubWPT Gold reference
screenshot; tweak in config.json ("layout") if your app differs.
"""

DEFAULT_LAYOUT = {
    # HSV range of the felt (OpenCV H is 0..180)
    "felt_hsv_lo": [40, 60, 40],
    "felt_hsv_hi": [90, 255, 255],
    # other table themes, tried as well (the largest blob wins):
    # 1) red table (wraps around hue 0)
    # 2) warm-lit olive-green octagonal table (ClubWPT Gold special event / treasure hall theme)
    "felt_hsv_extra": [
        [[[0, 120, 50], [8, 255, 255]], [[172, 120, 50], [180, 255, 255]]],
        [[[28, 45, 40], [52, 255, 255]]],
    ],
    "seats": [
        # stack: where the "19.7 BB" text sits.   bet: where that seat's bet chips land.
        # btn: where the white "D" dealer button sits when that seat is on the button.
        {"stack": [0.540, 1.100], "bet": [0.420, 0.680], "btn": [0.420, 0.846]},   # 0 hero, bottom centre
        {"stack": [0.095, 0.923], "bet": [0.250, 0.750], "btn": [0.267, 0.850]},   # 1 bottom left
        {"stack": [-0.060, 0.448], "bet": [0.170, 0.410], "btn": [0.067, 0.576]},  # 2 left
        {"stack": [0.062, 0.051], "bet": [0.292, 0.157], "btn": [0.233, 0.031]},   # 3 top left
        {"stack": [0.456, -0.087], "bet": [0.450, 0.120], "btn": [0.552, 0.027]},  # 4 top centre
        {"stack": [0.933, 0.051], "bet": [0.708, 0.157], "btn": [0.760, 0.031]},   # 5 top right
        {"stack": [1.056, 0.452], "bet": [0.830, 0.410], "btn": [0.927, 0.576]},   # 6 right
        {"stack": [0.900, 0.925], "bet": [0.750, 0.750], "btn": [0.727, 0.849]},   # 7 bottom right
    ],
    # alternate seat layouts: each frame takes the layout whose anchors match the most stacks,
    # breaking ties by total distance to those stacks (first layout wins an exact tie).
    # 1) 6-seat table: side seats sit lower (beside the bottom of the felt).
    # 2) 8-seat cash table: shorter felt (fh/fw ~ 0.419 vs 0.444), so bottom seats sit lower and
    #    side seats sit closer to the felt edges.
    "seats_alt": [[
        {"stack": [0.540, 1.100], "bet": [0.420, 0.680], "btn": [0.420, 0.846]},   # 0 hero, bottom centre
        {"stack": [0.002, 0.748], "bet": [0.200, 0.620], "btn": [0.171, 0.807]},   # 1 left, low
        {"stack": [0.045, 0.099], "bet": [0.292, 0.157], "btn": [0.233, 0.050]},   # 2 top left
        {"stack": [0.456, -0.087], "bet": [0.450, 0.120], "btn": [0.552, 0.027]},  # 3 top centre
        {"stack": [0.949, 0.099], "bet": [0.708, 0.157], "btn": [0.760, 0.050]},   # 4 top right
        {"stack": [0.993, 0.750], "bet": [0.800, 0.620], "btn": [0.829, 0.807]},   # 5 right, low
    ], [
        {"stack": [0.541, 1.212], "bet": [0.480, 0.746], "btn": [0.409, 0.850]},   # 0 hero, bottom centre
        {"stack": [0.087, 1.007], "bet": [0.245, 0.745], "btn": [0.260, 0.850]},   # 1 bottom left
        {"stack": [-0.012, 0.478], "bet": [0.170, 0.423], "btn": [0.121, 0.617]},  # 2 left
        {"stack": [0.060, 0.053], "bet": [0.241, 0.173], "btn": [0.233, 0.035]},   # 3 top left
        {"stack": [0.465, -0.076], "bet": [0.450, 0.130], "btn": [0.552, 0.030]},  # 4 top centre
        {"stack": [0.947, 0.059], "bet": [0.734, 0.171], "btn": [0.760, 0.035]},   # 5 top right
        {"stack": [1.020, 0.481], "bet": [0.830, 0.423], "btn": [0.879, 0.617]},   # 6 right
        {"stack": [0.920, 1.013], "bet": [0.739, 0.745], "btn": [0.740, 0.850]},   # 7 bottom right
    ], [
        # 3) 8-seat octagonal special-theme table (narrower felt, fh/fw ~ 0.497):
        #    side seats sit wider outside the felt and bottom seats sit lower.
        {"stack": [0.556, 1.200], "bet": [0.420, 0.720], "btn": [0.415, 0.850]},   # 0 hero, bottom centre
        {"stack": [0.023, 1.011], "bet": [0.210, 0.752], "btn": [0.230, 0.850]},   # 1 bottom left
        {"stack": [-0.164, 0.500], "bet": [0.111, 0.457], "btn": [0.045, 0.580]},  # 2 left
        {"stack": [-0.018, 0.069], "bet": [0.260, 0.160], "btn": [0.181, 0.049]},  # 3 top left
        {"stack": [0.455, -0.081], "bet": [0.455, 0.130], "btn": [0.560, 0.030]},  # 4 top centre
        {"stack": [1.031, 0.065], "bet": [0.740, 0.160], "btn": [0.819, 0.049]},   # 5 top right
        {"stack": [1.178, 0.500], "bet": [0.920, 0.457], "btn": [0.955, 0.580]},   # 6 right
        {"stack": [0.991, 1.011], "bet": [0.794, 0.752], "btn": [0.770, 0.850]},   # 7 bottom right
    ]],
    # hero hole-card area
    "hero_cards": [0.44, 0.76, 0.61, 1.00],          # u0, v0, u1, v1
    # community-card area (between the pot label and the bet chips)
    "board": [0.22, 0.27, 0.78, 0.66],
    # card-back sample box relative to each seat's stack anchor (du0, dv0, du1, dv1)
    "card_back_box": [-0.035, -0.22, 0.035, -0.13],
    "card_back_min_frac": 0.15,   # measured ~0.33 with cards, 0.0 without
    # max distance (in felt widths) for a text to belong to a seat
    "seat_radius": 0.085,
    "bet_radius": 0.14,
    # a seat whose stack anchor is closer than this (in felt widths) to the edge of the captured frame,
    # or beyond it, is reported as cut off by the capture region; the second, wider margin applies to
    # a seat no stack was read at (its text is then partly out of frame). Measured: 0.09 or more on the
    # HUD's own captures and 0.03 on a tight one with every name plate whole; -0.05 on one that lost
    # the right-hand seat and 0.016 on one that lost only that seat's stack
    "seat_edge_margin": 0.015,
    "seat_edge_margin_unread": 0.025,
}
