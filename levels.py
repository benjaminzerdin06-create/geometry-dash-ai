"""Reads a main level from your own Geometry Dash install and labels its objects.

Units are the game's: one block is 30, the floor is y = 0, up is positive.
The game's files are only read, never changed.
"""
import base64
import json
import zlib
from pathlib import Path

import numpy as np

GAME = Path(r"X:\Steam\steamapps\common\Geometry Dash")

ONLINE = Path(__file__).parent / "data" / "online"     # filled by online.py

SOLID, HAZARD, PORTAL, PAD, ORB, COIN = range(6)
LABELS = ["solid", "hazard", "portal", "pad", "orb", "coin"]

# id: (label, width, height, y offset of the hitbox, action)
# Actions: portals 0 cube, 1 ship, 2 ball, 3 UFO, 4 wave, 10 normal gravity, 11 flipped gravity, 20 normal size, 21 small.
#          pads and orbs 0 yellow, 1 pink, 2 blue.
OBJECTS = {}
for i in (1, 2, 3, 4, 6, 7):         # 5 is only painted filling
    OBJECTS[i] = (SOLID, 30, 30, 0, 0)
OBJECTS[40] = (SOLID, 30, 14, 0, 0)
for i in (62, 65, 66, 68):          # thin platforms: middle, right end, left end, single
    OBJECTS[i] = (SOLID, 30, 16, 0, 0)
for i in (69, 70, 71, 72, 74, 75, 83, 90, 91, 92, 93, 95, 96):       # 73 and 94 are painted filling, like 5
    OBJECTS[i] = (SOLID, 30, 30, 0, 0)
for _kind, _w, _h, _act in ((200, 35, 44, 30), (201, 33, 56, 31), (202, 51, 56, 32), (203, 65, 56, 33), (1334, 69, 56, 34)):
    OBJECTS[_kind] = (PORTAL, _w, _h, 0, _act)      # change how fast the level scrolls, see speed.py
OBJECTS[143] = (SOLID, 30, 30, 0, 1)     # a brick that breaks when something runs into it
OBJECTS[8] = (HAZARD, 6, 12, 0, 0)
OBJECTS[39] = (HAZARD, 6, 5.6, 0, 0)
OBJECTS[103] = (HAZARD, 4, 7.6, 0, 0)
OBJECTS[9] = (HAZARD, 9, 10.8, 0, 0)
OBJECTS[61] = (HAZARD, 9, 10.8, 0, 0)
OBJECTS[12] = (PORTAL, 34, 86, 0, 0)
OBJECTS[13] = (PORTAL, 34, 86, 0, 1)
OBJECTS[47] = (PORTAL, 34, 86, 0, 2)
OBJECTS[111] = (PORTAL, 34, 86, 0, 3)
OBJECTS[660] = (PORTAL, 34, 86, 0, 4)
OBJECTS[99] = (PORTAL, 31, 90, 0, 20)
OBJECTS[101] = (PORTAL, 31, 90, 0, 21)
OBJECTS[10] = (PORTAL, 25, 75, 0, 10)
OBJECTS[11] = (PORTAL, 25, 75, 0, 11)
OBJECTS[35] = (PAD, 25, 4, 0, 0)
OBJECTS[140] = (PAD, 25, 5, 0, 1)
OBJECTS[67] = (PAD, 25, 6, 0, 2)
OBJECTS[36] = (ORB, 36, 36, 0, 0)
OBJECTS[141] = (ORB, 36, 36, 0, 1)
OBJECTS[84] = (ORB, 36, 36, 0, 2)
for i in (142, 1329):                # the secret coins, and the coins in levels by other players
    OBJECTS[i] = (COIN, 30, 30, 0, 0)

# Known to be decoration, colour changes or mirror portals.
IGNORED = {5, 73, 94, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 41,
           45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 104, 105, 106,
           107}


# ramps: number -> width, height. Unturned, they rise to the right.
RAMPS = {}
RAMP_LIKE = {326, 327, 673, 674, 682, 683, 689, 690, 1743, 1744}        # called decoration in the list of objects, but solid
SLICE = 2.5                     # units: ramps and turned blocks are cut into upright slices of this width


def more_kinds(path=Path(__file__).parent / "data" / "objects.json"):
    """Adds the kinds of later levels from a list of all objects, if there is one: number -> type, size, picture.

    What is above was measured, so it stays. Returns the names of the new ones' pictures.
    """
    looks = {}
    for k, v in (json.loads(path.read_text()) if path.exists() else {}).items():
        k, kind, name = int(k), v["type"], str(v["frame"] or "")
        w, h = 30 * v["gridW"], 30 * v["gridH"]
        if k in RAMP_LIKE or "triangle" in name and kind == "solid":
            RAMPS[k] = {328: (30, 30), 329: (60, 30)}.get(k, (w, h))
            looks[k] = name.replace("_001.png", "")
            continue
        if k in OBJECTS or k in IGNORED or k == 0 or "triangle" in name or "slope" in name:
            if "triangle" in name or "slope" in name and kind == "deco":
                IGNORED.add(k)
            continue
        if kind == "solid" and w and h:
            OBJECTS[k] = (SOLID, w, h, 0, 0)
        elif kind == "hazard" and v.get("hitbox_radius"):
            OBJECTS[k] = (HAZARD, 1.6 * v["hitbox_radius"], 1.6 * v["hitbox_radius"], 0, 0)     # a circle, as a box
        elif kind == "hazard":
            a, b = v.get("spriteW") or w, v.get("spriteH") or h
            if not a or not b:
                continue
            OBJECTS[k] = (HAZARD, a * v.get("hitboxScaleX", 0.2 if "pike" in name else 0.3), b * v.get("hitboxScaleY", 0.4), 0, 0)
        elif kind in ("deco", "soliddeco", "pixel", "particle", "coin", "trigger"):
            IGNORED.add(k)
        else:
            continue
        looks[k] = name.replace("_001.png", "")
    return looks


NEW = more_kinds()


def raw_objects(number: int) -> list[dict]:
    folder = GAME / "Resources" / "levels" if number < 100 else ONLINE
    raw = (folder / f"{number}.txt").read_bytes().strip()
    raw = raw.replace(b"-", b"+").replace(b"_", b"/")
    text = zlib.decompress(base64.b64decode(raw + b"=" * (-len(raw) % 4)), 47).decode()
    out = []
    for item in text.split(";")[1:]:
        if item:
            f = item.split(",")
            out.append(dict(zip(f[::2], f[1::2])))
    return out


def slices(p):
    """A shape with straight sides, as upright boxes: left, bottom, right, top."""
    l, r, out = p[:, 0].min(), p[:, 0].max(), []
    n = max(int(np.ceil((r - l) / SLICE - 0.01)), 1)
    for i in range(n):
        a, b, ys = l + (r - l) * i / n, l + (r - l) * (i + 1) / n, []
        for m in (a, b, *p[(p[:, 0] >= a) & (p[:, 0] <= b), 0]):
            for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, 0)):
                if min(x0, x1) - 1e-6 <= m <= max(x0, x1) + 1e-6:
                    ys += [y0, y1] if abs(x1 - x0) < 1e-6 else [y0 + (y1 - y0) * (m - x0) / (x1 - x0)]
        if ys and max(ys) - min(ys) > 0.5:
            out.append((a, min(ys), b, max(ys)))
    return out


def first_moves(objects):
    """How far every group of a newer level is moved right at its start."""
    out = {}
    for o in objects:
        if o["1"] == "901" and "51" in o and float(o["2"]) <= 2 and float(o.get("10") or 0) <= 3:
            g = out.setdefault(o["51"], [0.0, 0.0])
            g[0] += float(o.get("28", 0))
            g[1] += float(o.get("29", 0))
    return out


def placed(o, moves):
    """Where an object really is, and its size sideways and upwards compared to normal."""
    x, y, size = float(o["2"]), float(o["3"]), float(o.get("32", 1))
    for g in o.get("57", "").split("."):
        if g in moves:
            x, y = x + moves[g][0], y + moves[g][1]
    return x, y, abs(float(o.get("128", size))), abs(float(o.get("129", size)))


class Level:
    """boxes: (n, 7) array of label, left, bottom, right, top, action, centre y; sorted by left."""

    def __init__(self, number: int):
        self.number = number
        rows, self.unknown = [], {}
        objects = raw_objects(number)
        moves = first_moves(objects)
        for o in objects:
            kind = int(o["1"])
            x, y, wide, tall = placed(o, moves)
            if o.get("121") == "1":             # marked as not to be touched
                continue
            angle = float(o.get("6", 0))
            if kind in RAMPS or kind in OBJECTS and OBJECTS[kind][0] == SOLID and round(angle) % 90:
                w, h = RAMPS[kind] if kind in RAMPS else OBJECTS[kind][1:3]
                p = np.array([(-w, -h), (w, -h), (w, h)] + ([] if kind in RAMPS else [(-w, h)])) / 2 * (wide, tall)
                p *= (-1 if o.get("4") == "1" else 1, -1 if o.get("5") == "1" else 1)
                a = np.radians(angle)           # clockwise
                p = p @ np.array([(np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))]) + (x, y)
                rows += [(SOLID, *q, 0, (q[1] + q[3]) / 2) for q in slices(p)]
                continue
            if kind not in OBJECTS:
                if kind not in IGNORED:
                    self.unknown.setdefault(kind, []).append((x, y))
                continue
            label, w, h, dy, action = OBJECTS[kind]
            w, h, dy = w * wide, h * tall, dy * tall
            turn = round(angle) % 360
            if turn in (90, 270):
                w, h, dy = h, w, 0
            elif turn == 180:
                dy = -dy
            if o.get("5") == "1":
                dy = -dy
            y += dy
            rows.append((label, x - w / 2, y - h / 2, x + w / 2, y + h / 2, action, y))
        rows.sort(key=lambda r: r[1])
        self.boxes = np.array(rows, np.float64)
        # where the screen turns into its mirror image (True) and back
        self.mirrors = sorted((float(o["2"]), o["1"] == "45") for o in objects if o["1"] in ("45", "46"))
        self.end = max(float(o["2"]) for o in objects) + 340


if __name__ == "__main__":
    for n in range(1, 11):
        lv = Level(n)
        count = {LABELS[k]: int((lv.boxes[:, 0] == k).sum()) for k in range(6)}
        print(n, count, "unknown:", {k: len(v) for k, v in sorted(lv.unknown.items())})
