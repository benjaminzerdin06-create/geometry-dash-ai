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

SOLID, HAZARD, PORTAL, PAD, ORB = range(5)
LABELS = ["solid", "hazard", "portal", "pad", "orb"]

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

# Known to be decoration, colour changes, coins or mirror portals.
IGNORED = {5, 73, 94, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 41,
           45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 104, 105, 106,
           107, 142}


def more_kinds(path=Path(__file__).parent / "data" / "objects.json"):
    """Adds the kinds of later levels from a list of all objects, if there is one: number -> type, size, picture.

    What is above was measured, so it stays. Returns the names of the new ones' pictures.
    """
    looks = {}
    for k, v in (json.loads(path.read_text()) if path.exists() else {}).items():
        k, kind, name = int(k), v["type"], str(v["frame"] or "")
        if k in OBJECTS or k in IGNORED or k == 0 or "triangle" in name or "slope" in name:
            continue                            # nobody knows slopes yet
        w, h = 30 * v["gridW"], 30 * v["gridH"]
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


class Level:
    """boxes: (n, 7) array of label, left, bottom, right, top, action, centre y; sorted by left."""

    def __init__(self, number: int):
        self.number = number
        rows, self.unknown = [], {}
        objects = raw_objects(number)
        for o in objects:
            kind = int(o["1"])
            x, y = float(o["2"]), float(o["3"])
            if kind not in OBJECTS:
                if kind not in IGNORED:
                    self.unknown.setdefault(kind, []).append((x, y))
                continue
            label, w, h, dy, action = OBJECTS[kind]
            turn = round(float(o.get("6", 0))) % 360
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
        count = {LABELS[k]: int((lv.boxes[:, 0] == k).sum()) for k in range(5)}
        print(n, count, "unknown:", {k: len(v) for k, v in sorted(lv.unknown.items())})
