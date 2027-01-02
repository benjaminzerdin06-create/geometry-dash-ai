"""How the player looks: put together from the game's own icon files, which are only read."""
import cv2
import numpy as np

from draw import sheet

HALF = 1.125                    # pixels a unit in a half-size picture
FINE = 4                        # the icon files have so many pixels for one unit
GREEN, CYAN = np.float32([0, 255, 125]), np.float32([255, 255, 0])
CUBE, SHIP, BALL, UFO, WAVE = range(5)
NAMES = {CUBE: "player_01", SHIP: "ship_01", BALL: "player_ball_01", UFO: "bird_01", WAVE: "dart_01"}
SIZE = 320                      # of the square that they are put together on


def put(canvas, part, ink, dx=0.0, dy=0.0, scale=1.0):
    """One piece of an icon on the canvas, centred dx to the right and dy up (icon pixels)."""
    p, (ox, oy) = part[0], part[1][:2]
    if scale != 1:
        p = cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = p.shape[:2]
    x, y = int(round(SIZE / 2 + dx + ox * scale - w / 2)), int(round(SIZE / 2 - dy - oy * scale - h / 2))
    solid, spot = p[..., 3:] / 255, canvas[y:y + h, x:x + w]
    spot[..., :3] = spot[..., :3] * (1 - solid) + p[..., :3] * (ink / 255 if ink is not None else 1)
    spot[..., 3:] = spot[..., 3:] * (1 - solid) + p[..., 3:]


def whole(mode, one=GREEN, two=CYAN):
    """The player as a picture with colours and how solid it is."""
    canvas = np.zeros((SIZE, SIZE, 4), np.float32)

    def icon(name, **at):
        s = sheet(f"icons/{name}-uhd")
        for part, ink in (("_2_001", two), ("_3_001", None), ("_001", one), ("_extra_001", None)):
            if name + part in s:
                p = s[name + part]
                put(canvas, (p[0] * 0.25, p[1]) if part == "_3_001" else p, ink, **at)      # the dome is made of glass
    if mode == SHIP:                            # measured on a ship and a UFO that lie on the floor
        icon("player_01", scale=0.55, dy=19.5)
    elif mode == UFO:
        icon("player_01", scale=0.55, dy=21)
    icon(NAMES[mode], dy={SHIP: -24.5, UFO: -23}.get(mode, 0))
    return canvas


if __name__ == "__main__":
    import sys
    row = []
    for m in range(5):
        c = whole(m)
        print(NAMES[m], {k: (v[0].shape[:2], v[1]) for k, v in sheet(f"icons/{NAMES[m]}-uhd").items()})
        row.append(c[..., :3] + (1 - c[..., 3:] / 255) * np.float32([30, 215, 89]))
    cv2.imwrite(sys.argv[1], np.hstack(row))
