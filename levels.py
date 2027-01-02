"""Reads a main level from your own Geometry Dash install and labels its objects.

Units are the game's: one block is 30, the floor is y = 0, up is positive.
The game's files are only read, never changed.
"""
import base64
import json
import zlib
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

GAME = Path(r"X:\Steam\steamapps\common\Geometry Dash")

ONLINE = Path(__file__).parent / "data" / "online"     # filled by online.py

SOLID, HAZARD, PORTAL, PAD, ORB, COIN, RAMP = range(7)
LABELS = ["solid", "hazard", "portal", "pad", "orb", "coin", "ramp"]

# id: (label, width, height, y offset of the hitbox, action)
# Actions: portals 0 cube, 1 ship, 2 ball, 3 UFO, 4 wave, 10 normal gravity, 11 flipped gravity, 20 normal size, 21 small.
#          5 robot, 6 spider, 7 swing, 70 nothing but has to be touched, 50 a second player comes, 51 it goes, 60 a teleport.
#          pads 0 yellow, 1 pink, 2 blue, 3 red. orbs 0 yellow, 1 pink, 2 blue, 3 green, 4 red, 5 black, 6 dash, 7 dash and turn over, 8 a switch, 9 one that is a trap, 10 and 11 to what is above and below.
#          solids 1 breaks, 3 a wave can slide along it, 5 bumping its head there is harmless, 6 it turns over there. dangers 1 = round.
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
OBJECTS[745] = (PORTAL, 34, 86, 0, 5)
OBJECTS[1331] = (PORTAL, 34, 86, 0, 6)
OBJECTS[1933] = (PORTAL, 34, 86, 0, 7)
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
OBJECTS[1022] = (ORB, 36, 36, 0, 3)
OBJECTS[1333] = (ORB, 36, 36, 0, 4)
OBJECTS[1330] = (ORB, 36, 36, 0, 5)
OBJECTS[1594] = (ORB, 36, 36, 0, 8)
OBJECTS[3004] = (ORB, 36, 36, 0, 10)
OBJECTS[1704] = (ORB, 36, 36, 0, 6)
OBJECTS[1751] = (ORB, 36, 36, 0, 7)
OBJECTS[1332] = (PAD, 25, 5, 0, 3)
OBJECTS[747] = (PORTAL, 16, 90, 0, 60)     # narrower than it looks: where it leads to there are often spikes close behind
for i in (142, 1329):                # the secret coins, and the coins in levels by other players
    OBJECTS[i] = (COIN, 30, 30, 0, 0)

# Known to be decoration, colour changes or mirror portals.
IGNORED = {5, 73, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 41,
           1755, 1859, 2866, 1813, 1829,            # marks blocks, see Level.build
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


def eased(kind, rate, t):
    """How far a movement has got after the part t of its time."""
    t = np.clip(t, 0, 1)
    def both(f):                                # slow at the beginning and at the end
        return np.where(t < 0.5, f(2 * t) / 2, 1 - f(2 - 2 * t) / 2)
    def power(q): return q ** rate
    def spring(q): return np.where((q <= 0) | (q >= 1), q, -2.0 ** (10 * (q - 1)) * np.sin((q - 1 - 0.3 / 4) * 2 * np.pi / 0.3))
    def bounce(q):
        q = 1 - q
        k, out = 7.5625, 0
        out = np.select([q < 1 / 2.75, q < 2 / 2.75, q < 2.5 / 2.75],
                        [k * q * q, k * (q - 1.5 / 2.75) ** 2 + 0.75, k * (q - 2.25 / 2.75) ** 2 + 0.9375], k * (q - 2.625 / 2.75) ** 2 + 0.984375)
        return 1 - out
    def steep(q): return np.where(q <= 0, 0, 2.0 ** (10 * (q - 1)))
    def sine(q): return 1 - np.cos(q * np.pi / 2)
    def back(q): return q * q * (2.70158 * q - 1.70158)
    if kind == 0:
        return t
    f = (power, spring, bounce, steep, sine, back)[(kind - 1) // 3]
    return (both(f), f(t), 1 - f(1 - t))[(kind - 1) % 3]


class Motion:
    """Where the groups of a level are at every moment. The player's place is a fixed function of time, so all of that is known.

    clock = see speed.py. A trigger that has to be touched is taken as touched: gates says where the player has to be for it.
    Only those that launch something deadly are traps: they are better left alone."""
    EVERY = 2                                   # steps between two looks

    def __init__(self, objects, clock, end):
        self.clock, self.gates, self.soft, self.traps = clock, [], [], []
        self.running = []                       # what every trigger that moves something has done so far
        self.switches = {}                      # which rings switch something: True = needed, False = a trap
        self.members = {}
        for o in objects:
            for g in self.groups(o):
                self.members.setdefault(g, []).append(o)
        unit = self.EVERY * 311.58 / 240        # all times are in time units, as in speed.py
        self.at = np.arange(0, float(clock.to_u(end)) + 400, unit)
        self.px = clock.to_x(self.at)
        self.moves, self.off, self.state, self.turns = {}, {}, {}, {}
        self.centres = {}
        for o in objects:
            for g in self.groups(o):
                self.centres.setdefault(g, o)
        groups = {}
        queue, n = [], 0
        for o in objects:
            if o["1"] not in ("901", "1049", "1268", "1346", "1594", "1616"):
                continue
            for g in self.groups(o):
                groups.setdefault(g, []).append(o)
            if o.get("62") == "1" and o.get("11") != "1":
                continue                        # only another trigger starts it
            if o.get("11") == "1":
                what, where = self.reach(o, set()), (float(o["2"]), float(o["3"]))
                if not what:                    # it only changes how the level looks
                    continue
                if o["1"] == "1594":
                    self.switches[where] = True in what
                elif True in what:
                    self.gates.append(where)
                elif None in what:
                    self.soft.append(where)
                else:
                    self.traps.append(where)
                if what == {False}:
                    continue
            n += 1
            heappush(queue, (float(clock.to_u(max(float(o["2"]), 0.0))), n, o))
        while queue and n < 200000:
            u, _, o = heappop(queue)
            if any(self.state.get(g) is False for g in self.groups(o)):
                continue
            to = o.get("51", "0")
            if o["1"] == "901":
                self.move(to, u, o)
            elif o["1"] == "1346":
                self.turn(to, u, o)
            elif o["1"] == "1616":              # stops what is moving
                k = np.searchsorted(self.at, u)
                for q, group, done in self.running:
                    if to in self.groups(q) and k < len(done):
                        self.moves[group][k:] -= done[k:] - done[k]
                        done[k:] = done[k].copy()
            elif o["1"] in ("1049", "1594"):
                on = o.get("56") == "1"
                self.state[to] = on
                off = self.off.setdefault(to, np.zeros(len(self.at), bool))
                off[self.at >= u] = not on
            else:
                for q in groups.get(to, []):
                    if q.get("62") == "1":
                        n += 1
                        heappush(queue, (u + float(o.get("63") or 0) * 311.58, n, q))

    @staticmethod
    def groups(o):
        return [g for g in o.get("57", "").split(".") if g]

    def reach(self, o, seen):
        """What a trigger does to things that can be touched: True = something that helps, False = something deadly,
        None = it pushes something deadly away a little, which is needed on that way, but there can be others. Blocks that give way a little do not count."""
        out = set()
        if id(o) in seen:
            return out
        seen.add(id(o))
        for q in self.members.get(o.get("51", "0"), []):
            if q["1"] in ("901", "1049", "1268", "1346", "1616"):
                if o["1"] in ("1049", "1594") or o["1"] == "1268" and q.get("62") == "1":
                    out |= self.reach(q, seen)
            elif o["1"] not in ("1268", "1616") and q.get("121") != "1":
                label = OBJECTS.get(int(q["1"]), (RAMP if int(q["1"]) in RAMPS else None,))[0]
                far = max(abs(float(o.get(k) or 0)) for k in ("28", "29", "68", "69"))
                if o["1"] in ("901", "1346") and far <= (30 if label == HAZARD else 20) and not float(o.get("69") or 0):
                    if label == HAZARD:
                        out.add(False if o.get("100") == "1" else None)
                elif label is not None:
                    out.add(label != HAZARD or o["1"] in ("1049", "1594") and o.get("56") != "1")
        return out

    def move(self, group, u, o):
        long = float(o.get("10") or 0) * 311.58
        t = (self.at - u) / long if long > 0 else (self.at >= u).astype(float)
        part = eased(int(o.get("30") or 0), float(o.get("85") or 2), t)
        way = self.moves.setdefault(group, np.zeros((len(self.at), 2)))
        before = way.copy()
        if o.get("100") == "1" and o.get("71") in self.centres and (o.get("395") or group) in self.centres:     # to where something else is
            there, here = self.centres[o["71"]], self.centres[o.get("395") or group]
            k = min(np.searchsorted(self.at, u), len(self.at) - 1)
            d = [float(there[c]) - float(here[c]) for c in ("2", "3")] + self.shift(there)[k] - self.shift(here)[k]
            for c in (0, 1):
                if o.get("101") != "21"[c]:
                    way[:, c] += d[c] * part
        elif o.get("58") == "1":                  # it stays beside the player
            way[:, 0] += np.interp(self.at, [u, u + max(long, 1e-3)], [0, 0]) + self.clock.to_x(np.clip(self.at, u, u + long)) - self.clock.to_x(u)
        else:
            way[:, 0] += float(o.get("28") or 0) * part
        way[:, 1] += float(o.get("29") or 0) * part
        self.running.append((o, group, way - before))

    def turn(self, group, u, o):
        """Turns a group around the thing that is its centre, clockwise."""
        long = float(o.get("10") or 0) * 311.58
        t = (self.at - u) / long if long > 0 else (self.at >= u).astype(float)
        part = eased(int(o.get("30") or 0), float(o.get("85") or 2), t)
        key = group, o.get("71", "0")
        if key[1] in self.centres:
            angle = np.radians(float(o.get("68") or 0) + 360 * float(o.get("69") or 0))
            self.turns[key] = self.turns.get(key, 0) - angle * part

    def shift(self, o):
        """How far an object has been moved, at every moment."""
        way = np.zeros((len(self.at), 2))
        for g in self.groups(o):
            if g in self.moves:
                way = way + self.moves[g]
        return way

    def touched(self, o):
        mine = self.groups(o)
        return any(g in self.moves or g in self.off for g in mine) or any(g in mine for g, _ in self.turns)

    def pieces(self, o, row):
        """A box of this object, as boxes that are there for a while, with from where to where the player finds them."""
        way, gone = self.shift(o), np.zeros(len(self.at), bool)
        for (g, c), angle in self.turns.items():
            if g in self.groups(o) and self.centres[c] is not o:
                mid = self.shift(self.centres[c]) + (float(self.centres[c]["2"]), float(self.centres[c]["3"]))
                here = np.array([(row[1] + row[3]) / 2, (row[2] + row[4]) / 2])
                d, cos, sin = way + here - mid, np.cos(angle), np.sin(angle)
                way = mid + np.c_[d[:, 0] * cos - d[:, 1] * sin, d[:, 0] * sin + d[:, 1] * cos] - here
        for g in self.groups(o):
            if g in self.off:
                gone = gone | self.off[g]
        near = (row[1] + way[:, 0] < self.px + 90) & (row[3] + way[:, 0] > self.px - 90) & ~gone
        out, k, which = [], 0, np.nonzero(near)[0]
        while k < len(which):
            a = b = which[k]
            while k + 1 < len(which) and which[k + 1] == b + 1 and np.abs(way[b + 1] - way[a]).max() < 1.0:
                k, b = k + 1, b + 1
            dx, dy = (way[a] + way[b]) / 2
            until = self.px[b + 1] if b + 1 < len(self.px) else 1e9
            out.append((row[0], row[1] + dx, row[2] + dy, row[3] + dx, row[4] + dy, row[5], row[6] + dy, self.px[a], until))
            k += 1
        return out


class Level:
    """boxes: (n, 7) array of label, left, bottom, right, top, action, centre y; sorted by left.

    whole = ramps stay in one piece (see step in sim.py), and things can move: then there are three columns more, from where
    to where (x) the player finds a box there, and the number of the box that stands for all pieces of the same thing."""

    def __init__(self, number: int, whole=False):
        self.number, self.unknown = number, {}
        objects = raw_objects(number)
        self.end = max(float(o["2"]) for o in objects) + 340
        motion = self.motion(objects) if whole else None
        moves = {} if motion else first_moves(objects)
        rest = [o for o in objects if not motion or not motion.touched(o)]
        moving = [motion.pieces(o, r) for o in objects if motion and motion.touched(o) for r in self.build([o], True, {})]
        rows = np.array(sorted(self.build(rest, whole, moves), key=lambda r: r[1]), np.float64)
        self.finish(rows, whole, motion, moving, objects)
        # where the screen turns into its mirror image (True) and back
        self.mirrors = sorted((float(o["2"]), o["1"] == "45") for o in objects if o["1"] in ("45", "46"))

    def build(self, objects, whole, moves):
        """The boxes of these objects where the level has them at first."""
        rows, ramps = [], {}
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
                w, h, dy = h, 25 if action == 60 else w, 0
            if o.get("5") == "1":
                dy = -dy
            y += dy
            if label == PORTAL and action < 10 and o.get("111") == "1":
                action += 0.5           # without a floor and a ceiling of its own
            if action == 10 and label == ORB and o.get("5") == "1":
                action = 11
            rows.append((label, x - w / 2, y - h / 2, x + w / 2, y + h / 2, action, y + float(o.get("54") or 0) if action == 60 else y))      # a teleport: where it leads to
        marks = [(float(o["2"]), float(o["3"])) for o in objects if o["1"] == "1755"]
        if marks:
            rows = [(SOLID, *r[1:5], 3, r[6]) if r[0] == SOLID and not r[5] and any(r[1] < x + 15 and r[3] > x - 15 and r[2] < y + 15 and r[4] > y - 15
                                                                                     for x, y in marks) else r for r in rows]
        return (piled(rows) if whole else rows) + list(ramps.values())

    def finish(self, rows, whole, motion, moving, objects):
        self.boxes = rows
        if whole and ((self.boxes[:, 0] == RAMP).any() or motion):
            n = len(self.boxes)
            self.boxes = np.c_[self.boxes, np.full(n, -1e9), np.full(n, 1e9), np.arange(n)]
        helpers = self.helpers(objects, motion) if whole else []
        if motion:
            extra = []
            for x, y in motion.traps:
                extra.append((HAZARD, x - 15, y - 15, x + 15, y + 15, 0, y, -1e9, 1e9, n + len(extra)))
            for i, r in enumerate(self.boxes[:n]):
                if r[0] == ORB and r[5] == 8:
                    needed = motion.switches.get(((r[1] + r[3]) / 2, r[6]))
                    self.boxes[i, 5] = 8 if needed else 9
                    if needed is None:
                        self.boxes[i, 1:5] -= 1e5           # does nothing
                    elif needed:
                        extra.append((HAZARD, r[3] + 29, r[6] - 60, r[3] + 31, r[6] + 60, 4, r[6], -1e9, 1e9, i))
            for x, y in motion.soft:
                me = n + len(extra)
                extra.append((PORTAL, x - 15, y - 15, x + 15, y + 15, 70, y, -1e9, 1e9, me))
                extra.append((HAZARD, x + 44, y - 50, x + 46, y + 300, 4, y, -1e9, 1e9, me))
            for x, y in motion.gates:           # it has to touch these on its way: everywhere else there is something deadly
                sizes = [b[5] for b in rows if b[0] == PORTAL and b[5] in (20, 21) and b[1] < x]
                room = 15 + 2 * (9 if sizes and sizes[-1] == 21 else 15) - 3
                for low, high in ((-500, y - room), (y + room, 3000)):
                    extra.append((HAZARD, x - 1, low, x + 1, high, 0, (low + high) / 2, -1e9, 1e9, n + len(extra)))
            for parts in moving:
                if parts:
                    last = n + len(extra) + max(range(len(parts)), key=lambda i: parts[i][3])
                    extra += [(*p, last) for p in parts]
            both = np.vstack([self.boxes, np.array(extra, np.float64).reshape(-1, 10)])
            order = np.argsort(both[:, 1], kind="stable")
            new = np.empty(len(both), int)
            new[order] = np.arange(len(both))
            self.boxes = both[order]
            self.boxes[:, 9] = new[self.boxes[:, 9].astype(int)]
        for act, l, b, r, t in helpers:
            b_ = self.boxes
            b_[(b_[:, 0] == SOLID) & (b_[:, 5] == 0) & (b_[:, 1] < r) & (b_[:, 3] > l) & (b_[:, 2] < t) & (b_[:, 4] > b), 5] = act

    @staticmethod
    def helpers(objects, motion):
        """Where bumping its head does something else. Some of these travel with the player for a while."""
        out = []
        for o in objects:
            act = {"1859": 5, "2866": 6}.get(o["1"])
            if not act:
                continue
            x, y = float(o["2"]), float(o["3"])
            w, h = (15 * float(o.get(k) or o.get("32") or 1) for k in ("128", "129"))
            out.append((act, x - w, y - h, x + w, y + h))
            for q in objects if motion else ():
                if q["1"] == "901" and q.get("58") == "1" and q.get("59") == "1" and q.get("51") in Motion.groups(o):
                    start = float(q["2"])
                    out.append((act, start, -1e9, float(motion.clock.to_x(motion.clock.to_u(start) + float(q.get("10") or 0) * 311.58)), 1e9))
        return out

    def motion(self, objects):
        """Only for levels in which something moves or comes and goes."""
        if not any(o["1"] in ("901", "1049", "1346") for o in objects):
            return None
        from speed import Clock
        speeds = [self.boxed(o) for o in objects if OBJECTS.get(int(o["1"]), (None,) * 5)[0] == PORTAL and 30 <= OBJECTS[int(o["1"])][4] < 50]
        return Motion(objects, Clock(np.array(sorted(speeds, key=lambda r: r[1]), np.float64).reshape(-1, 7)), self.end)

    @staticmethod
    def boxed(o):
        label, w, h, _, action = OBJECTS[int(o["1"])]
        x, y = float(o["2"]), float(o["3"])
        return label, x - w / 2, y - h / 2, x + w / 2, y + h / 2, action, y


if __name__ == "__main__":
    for n in range(1, 11):
        lv = Level(n)
        count = {LABELS[k]: int((lv.boxes[:, 0] == k).sum()) for k in range(7)}
        print(n, count, "unknown:", {k: len(v) for k, v in sorted(lv.unknown.items())})
