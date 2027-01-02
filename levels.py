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

SOLID, HAZARD, PORTAL, PAD, ORB, COIN, RAMP = range(7)
LABELS = ["solid", "hazard", "portal", "pad", "orb", "coin", "ramp"]

# id: (label, width, height, y offset of the hitbox, action)
# Actions: portals 0 cube, 1 ship, 2 ball, 3 UFO, 4 wave, 10 normal gravity, 11 flipped gravity, 20 normal size, 21 small.
#          50 a second player comes, 51 it goes. pads and orbs 0 yellow, 1 pink, 2 blue. dangers 1 = round.
OBJECTS = {}
for i in (1, 2, 3, 4, 6, 7):         # 5 is only painted filling
    OBJECTS[i] = (SOLID, 30, 30, 0, 0)
OBJECTS[40] = (SOLID, 30, 14, 0, 0)
for i in (62, 65, 66, 68):          # thin platforms: middle, right end, left end, single
    OBJECTS[i] = (SOLID, 30, 16, 0, 0)
for i in (69, 70, 71, 72, 74, 75, 83, 90, 91, 92, 93, 94, 95, 96):       # 73 is painted filling, like 5
    OBJECTS[i] = (SOLID, 30, 30, 0, 0)
for _kind, _w, _h, _act in ((200, 35, 44, 30), (201, 33, 56, 31), (202, 51, 56, 32), (203, 65, 56, 33), (1334, 69, 56, 34)):
    OBJECTS[_kind] = (PORTAL, _w, _h, 0, _act)      # change how fast the level scrolls, see speed.py
OBJECTS[143] = (SOLID, 30, 30, 0, 1)     # a brick that breaks when something runs into it
OBJECTS[8] = (HAZARD, 6, 12, 0, 0)
OBJECTS[39] = (HAZARD, 6, 5.6, 0, 0)
OBJECTS[103] = (HAZARD, 4, 7.6, 0, 0)
OBJECTS[9] = (HAZARD, 9, 10.8, 0, 0)
OBJECTS[61] = (HAZARD, 9, 7.2, 0, 0)
OBJECTS[135] = (HAZARD, 14.1, 20, 0, 0)
OBJECTS[919] = (HAZARD, 25, 6, 0, 0)
OBJECTS[12] = (PORTAL, 34, 86, 0, 0)
OBJECTS[13] = (PORTAL, 34, 86, 0, 1)
OBJECTS[47] = (PORTAL, 34, 86, 0, 2)
OBJECTS[111] = (PORTAL, 34, 86, 0, 3)
OBJECTS[660] = (PORTAL, 34, 86, 0, 4)
OBJECTS[99] = (PORTAL, 31, 90, 0, 20)
OBJECTS[101] = (PORTAL, 31, 90, 0, 21)
OBJECTS[10] = (PORTAL, 25, 75, 0, 10)
OBJECTS[11] = (PORTAL, 25, 75, 0, 11)
OBJECTS[286] = (PORTAL, 34, 86, 0, 50)
OBJECTS[287] = (PORTAL, 34, 86, 0, 51)
OBJECTS[35] = (PAD, 25, 4, 0, 0)
OBJECTS[140] = (PAD, 25, 5, 0, 1)
OBJECTS[67] = (PAD, 25, 6, 0, 2)
OBJECTS[36] = (ORB, 36, 36, 0, 0)
OBJECTS[141] = (ORB, 36, 36, 0, 1)
OBJECTS[84] = (ORB, 36, 36, 0, 2)
for i in (142, 1329):                # the secret coins, and the coins in levels by other players
    OBJECTS[i] = (COIN, 30, 30, 0, 0)

# Known to be decoration, colour changes or mirror portals.
IGNORED = {5, 73, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 41,
           45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 104, 105, 106,
           107}


# ramps: number -> width, height. Unturned, they rise to the right. Many other slopes are only painted.
RAMPS = {k: (30, 30) for k in (289, 294, 299, 305, 309, 315, 321, 326, 331, 337, 343, 349, 353, 371, 483, 492, 651, 665, 673, 709, 711,
                               726, 728, 886, 1338, 1341, 1344, 1723, 1743, 1745, 1747, 1749, 1906)}
RAMPS |= {k: (60, 30) for k in (291, 295, 301, 307, 311, 317, 323, 327, 333, 339, 345, 351, 355, 372, 484, 493, 652, 666, 674, 710, 712,
                                727, 729, 887, 1339, 1342, 1345, 1724, 1744, 1746, 1748, 1750, 1907)}
SPIKY = {363: (30, 30), 366: (30, 30), 1717: (30, 30), 364: (60, 30), 367: (60, 30), 1718: (60, 30)}        # covered with spikes
THIN = {243, 244, 422, 447, 1720, 1721, 1726, 1729}     # spikes that are less wide than they look
ROUND = {98: 12.0, 1707: 12.0, 183: 15.66}              # saw blades: measured radius
SLICE = 2.5                     # units: ramps and turned blocks are cut into upright slices of this width


def more_kinds(path=Path(__file__).parent / "data" / "objects.json"):
    """Adds the kinds of later levels from a list of all objects, if there is one: number -> type, size, picture.

    What is above was measured, so it stays. Returns the names of the new ones' pictures.
    """
    looks = {}
    for k, v in (json.loads(path.read_text()) if path.exists() else {}).items():
        k, kind, name = int(k), v["type"], str(v["frame"] or "")
        w, h = 30 * v["gridW"], 30 * v["gridH"]
        if k in RAMPS or k in SPIKY:
            looks[k] = name.replace("_001.png", "")
            continue
        if k in OBJECTS or k in IGNORED or k == 0 or kind == "deco" and ("triangle" in name or "slope" in name):
            if kind == "deco" and ("triangle" in name or "slope" in name):
                IGNORED.add(k)
            continue
        if kind == "solid" and w and h:
            OBJECTS[k] = (SOLID, w, h, 0, 0)
        elif kind == "hazard" and v.get("hitbox_radius"):
            size = 2 * ROUND.get(k, v["hitbox_radius"])
            OBJECTS[k] = (HAZARD, size, size, 0, 1)
        elif kind == "hazard":
            a, b = v.get("spriteW") or w, v.get("spriteH") or h
            if not a or not b:
                continue
            OBJECTS[k] = (HAZARD, a * v.get("hitboxScaleX", 0.2 if "pike" in name or k in THIN else 0.3), b * v.get("hitboxScaleY", 0.4), 0, 0)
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


def piled(rows):
    """Joins blocks that stand right on top of each other, and those at the same place: nothing can touch a wall from inside."""
    blocks = sorted((r for r in rows if r[0] == SOLID and not r[5]), key=lambda r: (round(r[1], 1), round(r[3], 1), r[2]))
    out = [r for r in rows if r[0] != SOLID or r[5]]
    last = None
    for r in blocks:
        if last and abs(r[1] - last[1]) < 0.1 and abs(r[3] - last[3]) < 0.1 and r[2] <= last[4] + 0.1:
            top = max(r[4], last[4])
            last = (SOLID, *last[1:4], top, 0, (last[2] + top) / 2)
            out[-1] = last
        else:
            last = r
            out.append(r)
    return out


class Level:
    """boxes: (n, 7) array of label, left, bottom, right, top, action, centre y; sorted by left.

    whole = ramps stay in one piece (see step in sim.py), and things can move: then there are three columns more, from where
    to where (x) the player finds a box there, and the number of the box that stands for all pieces of the same thing."""

    def __init__(self, number: int, whole=False):
        self.number = number
        rows, ramps, self.unknown = [], {}, {}
        objects = raw_objects(number)
        moves = first_moves(objects)
        for o in objects:
            kind = int(o["1"])
            x, y, wide, tall = placed(o, moves)
            if o.get("121") == "1":             # marked as not to be touched
                continue
            angle = float(o.get("6", 0))
            turn = round(angle) % 360
            if kind in RAMPS or kind in SPIKY:      # they can't stand at an angle, only the picture does
                w, h = RAMPS.get(kind) or SPIKY[kind]
                p = np.array([(-w, -h), (w, -h), (w, h)]) / 2 * (wide, tall)
                p *= (-1 if o.get("4") == "1" else 1, -1 if o.get("5") == "1" else 1)
                a = np.radians(turn // 90 * 90)     # clockwise
                p = p @ np.array([(np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))]) + (x, y)
                (l, b), (r, t) = p.min(0), p.max(0)
                if not whole:
                    rows += [(HAZARD if kind in SPIKY else SOLID, *q, 0, (q[1] + q[3]) / 2) for q in slices(p)]
                    continue
                away = [min(np.hypot(*(p - c).T)) for c in [(l, t), (r, t), (r, b), (l, b)]]        # the corner that it does not have
                act = int(np.argmax(away))
                place = (round(l), round(b), round(r), round(t), act)
                if place not in ramps or kind in SPIKY:         # often there are several at the same place
                    ramps[place] = (RAMP, l, b, r, t, act + (4 if kind in SPIKY else 0), (b + t) / 2)
                continue
            if kind not in OBJECTS:
                if kind not in IGNORED:
                    self.unknown.setdefault(kind, []).append((x, y))
                continue
            label, w, h, dy, action = OBJECTS[kind]
            w, h, dy = w * wide, h * tall, dy * tall
            if label == HAZARD and not action and turn % 90:        # a turned spike: an upright box that covers as much
                a = np.radians(turn)
                wide, tall = abs(w * np.cos(a)) + abs(h * np.sin(a)), abs(w * np.sin(a)) + abs(h * np.cos(a))
                if max(w, h) > 20:
                    p = np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) / 2
                    p = p @ np.array([(np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))]) + (x, y)
                    rows += [(HAZARD, *q, 0, (q[1] + q[3]) / 2) for q in slices(p)]
                    continue
                w, h = (v * np.sqrt(w * h / (wide * tall)) for v in (wide, tall))
            elif turn == 180:
                dy = -dy
            elif turn:              # also a block that stands at an angle: what you run into is upright
                w, h, dy = h, w, 0
            if o.get("5") == "1":
                dy = -dy
            y += dy
            rows.append((label, x - w / 2, y - h / 2, x + w / 2, y + h / 2, action, y))
        rows = sorted((piled(rows) if whole else rows) + list(ramps.values()), key=lambda r: r[1])
        self.boxes = np.array(rows, np.float64)
        if whole and (self.boxes[:, 0] == RAMP).any():
            n = len(self.boxes)
            self.boxes = np.c_[self.boxes, np.full(n, -1e9), np.full(n, 1e9), np.arange(n)]
        # where the screen turns into its mirror image (True) and back
        self.mirrors = sorted((float(o["2"]), o["1"] == "45") for o in objects if o["1"] in ("45", "46"))
        self.end = max(float(o["2"]) for o in objects) + 340


if __name__ == "__main__":
    for n in range(1, 11):
        lv = Level(n)
        count = {LABELS[k]: int((lv.boxes[:, 0] == k).sum()) for k in range(7)}
        print(n, count, "unknown:", {k: len(v) for k, v in sorted(lv.unknown.items())})
