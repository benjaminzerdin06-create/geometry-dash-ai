"""Draws levels in the game's own style, as extra training pictures for the second AI's eyes.

    python draw.py 11 --x 3000 --out scene.png

The real game shows about one level a minute and every spot has to be labelled afterwards. Here a
level is drawn from its file with the pictures in your own copy of the game, from any place and
in random colours, and the labels are known exactly. The game's files are only read.
"""
import json
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from levels import COIN, GAME, HAZARD, NEW, OBJECTS, ORB, PAD, PORTAL, SOLID, Level, raw_objects, first_moves, placed

PX = 1.125                      # pixels per unit in a half-size (640 x 360) picture
ME = 469.5 / 2                  # the player's column
ART = GAME / "Resources"

# object number: its picture. Where several blocks look alike, any of them teaches the same.
LOOKS = {1: "square_01", 2: "square_02", 3: "square_03", 4: "square_04", 5: "square_05", 6: "square_06", 7: "square_07",
         8: "spike_01", 39: "spike_02", 103: "spike_03", 9: "pit_01", 61: "pit_04", 10: "portal_01", 11: "portal_02",
         12: "portal_03", 13: "portal_04", 45: "portal_05", 46: "portal_06", 47: "portal_07",
         99: "portal_08", 101: "portal_09", 111: "portal_10", 660: "portal_13",
         35: "bump_01", 140: "bump_03", 67: "gravbump_01", 36: "ring_01", 141: "ring_03", 84: "gravring_01",
         40: "plank_01", 62: "square_b_01", 65: "square_b_04", 66: "square_b_05", 68: "square_b_06",
         69: "square_f_01", 70: "square_f_02", 71: "square_f_03", 72: "square_f_05", 73: "square_c_05", 74: "square_f_06",
         75: "square_f_07", 83: "square_08", 90: "black_01", 91: "black_02", 92: "black_03", 93: "black_04",
         94: "black_05", 95: "black_06", 96: "black_07", 15: "rod_01", 16: "rod_02", 17: "rod_03",
         18: "d_spikes_01", 19: "d_spikes_02", 20: "d_spikes_03", 21: "d_spikes_04", 41: "chain_01", 48: "d_cloud_01",
         49: "d_cloud_02", 50: "d_ball_01", 51: "d_ball_02", 52: "d_ball_03", 53: "d_ball_04", 54: "d_ball_05",
         60: "d_ball_06", 106: "d_link_01", 107: "d_wheel_01", 142: "secretCoin_01", 1329: "secretCoin_2_01", 143: "brick_02",
         200: "boost_01", 201: "boost_02", 202: "boost_03", 203: "boost_04", 1334: "boost_05"}
LOOKS.update({k: v for k, v in NEW.items() if k not in LOOKS})
# other pictures that the game has for the same things. Levels use some of them a hundred times more
# often than others, and new levels use ones that are in none of the levels here.
SPIKES = {8: ("spike_01", "colorSpike_01", "gdh_spike_01", "iceSpike_01"), 39: ("spike_02", "colorSpike_02", "gdh_spike_02", "iceSpike_02"),
          103: ("spike_03", "colorSpike_03", "gdh_spike_03", "iceSpike_03"),
          40: ("plank_01", "colorPlank_01", "plank_01_02", "plank005_01", "plank005b_01", "plank007_01", "plank007_02", "plank007_03")}
BLOCKS = (r"black_0[1-7]", r"square_0[1-46-8]", r"square_b?_?f_0\d", r"square_g_(03|04|06|07|08|09|1\d)", r"square_h_0\d", r"block001_0\d", r"block002_0\d",
          r"block005_(04|04b|08|12|13)", r"block005b_(04|04b|08|12|13)", r"block006_\d+", r"block007_0\d", r"block007b_0[678]",
          r"block009_0\d", r"block009b_0\d", r"block009c_(01|10|11|base)", r"block010_0\d", r"block011b_0\d", r"block012_0\d",
          r"block012b_\d+", r"block013_0\dc", r"gdh_01_[12]", r"gdh_03_1_o[1-4]", r"lightsquare_0\d_01", r"blockOutline_01")
SAWS = r"(sawblade_0\d|blade_0[23]|lightBlade_0[23]|darkblade_0[23]|spikewheel_02)"
BEHIND = {5, 73, 94, 15, 16, 17, 18, 19, 20, 21, 41, 48, 49, 50, 51, 52, 53, 54, 60, 106, 107}


def sheet(name):
    """The small pictures of one of the game's picture sheets, with their colours multiplied by how solid they are."""
    whole = cv2.imread(str(ART / f"{name}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    text = (ART / f"{name}.plist").read_text()
    out = {}
    for m in re.finditer(r"<key>([A-Za-z0-9_]+)\.png</key>\s*<dict>(.*?)</dict>", text, re.S):
        def numbers(key):
            found = re.search(rf"<key>{key}</key>\s*<string>(.*?)</string>", m.group(2)).group(1)
            return [int(float(v)) for v in re.findall(r"-?[\d.]+", found)]
        x, y, w, h = numbers("textureRect")
        turned = "<true/>" in m.group(2).split("textureRotated")[1]
        p = whole[y:y + (w if turned else h), x:x + (h if turned else w)]
        out[m.group(1)] = (np.rot90(p).copy() if turned else p.copy(), numbers("spriteOffset"))
    return out


@lru_cache(None)
def sprites():
    out = {**sheet("GJ_GameSheet-hd"), **sheet("GJ_GameSheet02-hd")}
    for k in range(1, 8):                       # black blocks with a white line where they end
        p = out[f"square_0{k}_001"][0].copy()
        line = p[..., :3].min(2) > 160
        p[...], p[line], p[..., 3] = 0, 255, 255
        out[f"black_0{k}_001"] = p, [0, 0]
    for name in [k for k in out if re.fullmatch(r"square_b_0\d_001", k)]:     # black too, with a line on the flat side
        p, at = out[name]
        solid = p[..., 3:] / 255
        p[..., :3] = 0
        p[:3, :, :3] = 255 * solid[:3]
        out[name] = p, at
    return out


@lru_cache(None)
def own_colour(name):
    """The typical colour of a bright picture."""
    p = sprites()[name][0]
    c = p[(p[..., 3] > 200) & (p[..., :3].max(2) - p[..., :3].min(2) > 90)][:, :3]
    return np.float32(np.median(c, 0) / 255) if len(c) else np.ones(3, np.float32)


@lru_cache(None)
def alike(pattern, least=50, most=70):
    """The names of all pictures of about this size (60 = one block) whose name fits a pattern."""
    return tuple(sorted(k[:-4] for k, (p, _) in sprites().items() if k.endswith("_001") and re.fullmatch(pattern, k[:-4])
                        and least <= min(p.shape[:2]) and max(p.shape[:2]) <= most))


def disguise(rng):
    """Another look for the blocks, spikes and thin platforms of a picture: names for every kind, and the blocks' colour."""
    out = {}
    for kind, names in SPIKES.items():
        out[kind] = (str(rng.choice([n for n in names if n + "_001" in sprites()])),)
    for kind, thing in OBJECTS.items():
        if thing[:3] == (SOLID, 30, 30) and thing[4] == 0:
            out[kind] = ()
    family = alike(BLOCKS[rng.integers(len(BLOCKS))]) or alike(BLOCKS[0])
    if rng.random() < 0.3:                      # two styles in one picture
        family += alike(BLOCKS[rng.integers(len(BLOCKS))])
    for kind in out:
        out[kind] = out[kind] or family
    return out, 0.3 + 0.7 * colour(rng, 0.5) if rng.random() < 0.7 else np.ones(3, np.float32)


def additions(rng, known, x, up):
    """Jump pads, rings and portals that the level does not have: as items to draw, and their hitboxes.

    The levels here have hardly any pink and blue pads, or portals that lie flat.
    """
    items, boxes = [], []
    near = known[(known[:, 3] > x - 150) & (known[:, 1] < x + 380)]
    solid = near[near[:, 0] == SOLID]
    ground = [(l + 15, u) for _, l, _, r, u in solid[:, :5] if 28 < r - l < 32] + [(v // 30 * 30 + 15, 0) for v in rng.uniform(x - 60, x + 330, 4)]

    def free(l, d, r, u, space):
        return not any(((n[:, 3] > l - space) & (n[:, 1] < r + space) & (n[:, 4] > d) & (n[:, 2] < u)).any()
                       for n in (near, np.array(boxes).reshape(-1, near.shape[1])))
    if rng.random() < 0.35:                     # a mirror portal: looks like others, but is not one of the labels
        ox, oy, flat = x + rng.uniform(-60, 330), up + rng.uniform(20, 270), 90 if rng.random() < 0.3 else 0
        w, h = (100, 50) if flat else (50, 100)
        if free(ox - w / 2, oy - h / 2, ox + w / 2, oy + h / 2, 4):
            items.append((ox, oy, int(rng.choice([45, 45, 46])), False, False, flat, 1.0))
            boxes.append(np.r_[9, ox - w / 2, oy - h / 2, ox + w / 2, oy + h / 2, np.zeros(near.shape[1] - 5)])
    if rng.random() < 0.7:                      # something that changes the speed, often below a portal
        kind = int(rng.choice([200, 201, 202, 203, 1334]))
        ox, oy, (_, w, h) = x + rng.uniform(-60, 330), up + rng.uniform(20, 270), OBJECTS[kind][:3]
        for hy in (oy, oy + 60 + rng.uniform(0, 30)) if rng.random() < 0.2 else (oy,):
            if free(ox - w / 2, hy - h / 2, ox + w / 2, hy + h / 2, 2):
                items.append((ox, hy, kind, False, False, 0, 1.0))
                part = np.zeros(near.shape[1])
                part[:7] = PORTAL, ox - w / 2, hy - h / 2, ox + w / 2, hy + h / 2, OBJECTS[kind][4], hy
                boxes.append(part)
    if rng.random() < 0.25:                     # a pile of bricks that break, often with blocks on it
        ox, low = (x + rng.uniform(-60, 330)) // 30 * 30 + 15, max(up + rng.uniform(-30, 200), 0) // 30 * 30
        wide, high, top = rng.integers(1, 4), rng.integers(1, 6), rng.integers(0, 3)
        if free(ox - 15, low + 0.5, ox + 30 * wide - 15, low + 30 * (high + top), 0):
            for i in range(wide):
                for j in range(high + top):
                    kind, cy = 143 if j < high else 69, low + 30 * j + 15
                    items.append((ox + 30 * i, cy, kind, False, False, 0, 1.0))
                    part = np.zeros(near.shape[1])
                    part[:7] = SOLID, ox + 30 * i - 15, cy - 15, ox + 30 * i + 15, cy + 15, OBJECTS[kind][4], cy
                    boxes.append(part)
    for _ in range(rng.integers(1, 4) if rng.random() < 0.4 else 0):        # coins: there are only three in a level
        ox, oy = x + rng.uniform(-60, 330), up + rng.uniform(15, 270)
        if free(ox - 15, oy - 15, ox + 15, oy + 15, 3):
            items.append((ox, oy, int(rng.choice([k for k in (142, 1329) if k in LOOKS])), False, False, 0, 1.0))
            part = np.zeros(near.shape[1])
            part[:7] = COIN, ox - 15, oy - 15, ox + 15, oy + 15, 0, oy
            boxes.append(part)
    for _ in range(rng.integers(1, 9)):
        what = rng.random()
        if what < 0.4:                          # a pad on a block or on the floor, sometimes several in a row
            kind = int(rng.choice([35, 140, 140, 67]))
            sx, top = ground[rng.integers(len(ground))]
            places = [(sx + 30 * k, top + OBJECTS[kind][2] / 2, 0) for k in range(rng.integers(1, 4) if rng.random() < 0.2 else 1)]
        else:
            kind = int(rng.choice([36, 141, 84] if what < 0.6 else [k for k in (10, 11, 12, 13, 47, 99, 101, 111, 111, 660, 660) if k in OBJECTS]))
            flat = 90 if what >= 0.6 and rng.random() < 0.3 else 0
            places = [(x + rng.uniform(-60, 330), up + rng.uniform(20, 270), flat)]
        for ox, oy, turn in places:
            _, w, h = OBJECTS[kind][:3]
            w, h = (h, w) if turn else (w, h)
            l, d, r, u = ox - w / 2, oy - h / 2, ox + w / 2, oy + h / 2
            if free(l, d + 0.5, r, u + 12, 0 if what < 0.4 else 4):
                two = [kind]
                if what >= 0.6 and not turn and rng.random() < 0.4:     # levels often put two portals in one place
                    two.append(int(rng.choice([k for k in (10, 11, 12, 13, 47, 99, 101, 111, 660) if OBJECTS[k][4] // 10 != OBJECTS[kind][4] // 10])))
                for k in two:
                    shift = 0 if k == kind else int(rng.integers(-3, 4)) * 5
                    _, w, h = OBJECTS[k][:3]
                    w, h = (h, w) if turn else (w, h)
                    items.append((ox + shift, oy, k, False, False, turn, 1.0))
                    part = np.zeros(near.shape[1])
                    part[:7] = OBJECTS[k][0], ox + shift - w / 2, oy - h / 2, ox + shift + w / 2, oy + h / 2, OBJECTS[k][4], oy
                    boxes.append(part)
    return items, boxes


@lru_cache(4096)
def stamp(name, flip_x, flip_y, turn, size):
    """A picture at the right size and angle, and where its middle belongs compared to the object's."""
    p, (ox, oy) = sprites()[name]
    wide, tall = size if isinstance(size, tuple) else (size, size)
    p = cv2.resize(p, [max(round(v * PX / 2 * q), 1) for v, q in zip(p.shape[1::-1], (wide, tall))], interpolation=cv2.INTER_AREA)
    ox, oy = ox * PX / 2 * wide, oy * PX / 2 * tall
    if flip_x:
        p, ox = p[:, ::-1], -ox
    if flip_y:
        p, oy = p[::-1], -oy
    if turn:
        h, w = p.shape[:2]
        n = int(np.ceil(np.hypot(h, w))) + 1
        m = cv2.getRotationMatrix2D((w / 2, h / 2), -turn, 1)
        m[:, 2] += (n - w) / 2, (n - h) / 2
        p = cv2.warpAffine(p, m, (n, n))
        a = np.radians(turn)
        ox, oy = ox * np.cos(a) + oy * np.sin(a), oy * np.cos(a) - ox * np.sin(a)
    return np.ascontiguousarray(p), ox, -oy


def paste(canvas, p, c, r, tint=None, fade=1.0):
    """Puts a stamp with its middle at column c and row r."""
    h, w = p.shape[:2]
    left, top = int(round(c - w / 2)), int(round(r - h / 2))
    a, b = max(left, 0), min(left + w, canvas.shape[1])
    t, u = max(top, 0), min(top + h, canvas.shape[0])
    if a >= b or t >= u:
        return
    q = p[t - top:u - top, a - left:b - left]
    alpha = q[..., 3:] / 255 * fade
    ink = q[..., :3] if tint is None else q[..., :3] * tint
    spot = canvas[t:u, a:b]
    spot += (ink - spot) * alpha


def colour(rng, low=0.2, high=1.0, strong=120):
    """A random strong colour, as the game's levels have."""
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(strong, 256), int(255 * rng.uniform(low, high))]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


@lru_cache(None)
def backdrops(kind):
    """The game's backgrounds or grounds, in grey and at half size."""
    files = sorted(ART.glob("game_bg_*_001-hd.png" if kind == "bg" else "groundSquare_*_001-hd.png"))[:20]
    out = []
    for f in files:
        p = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if p is not None:
            size = PX / 2 * (1.2 if kind == "bg" else 1)
            p = cv2.resize(p, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
            out.append(np.repeat(p.max(2, keepdims=True), 3, 2).astype(np.float32) / 255)
    return out


def tiled(p, left, top, h, w):
    """A piece of a picture that repeats forever."""
    out, r = np.empty((h, w, 3), np.float32), 0
    while r < h:
        a, c = (r + int(top)) % p.shape[0], 0
        n = min(p.shape[0] - a, h - r)
        while c < w:
            b = (c + int(left)) % p.shape[1]
            m = min(p.shape[1] - b, w - c)
            out[r:r + n, c:c + m] = p[a:a + n, b:b + m]
            c += m
        r += n
    return out


SOIL = 0.35                     # how strong the pattern of the ground is


def tinted(picture, ink):
    """The picture times a colour."""
    return cv2.multiply(picture, (*map(float, ink), 0.0))


@lru_cache(None)
def parts(kind, path=Path(__file__).parent / "data" / "objects.json"):
    """The other pictures that a block or spike is made of: those behind its own and those in front.

    Each is a name, how far it is turned, and whether it is black.
    """
    d = json.loads(path.read_text(encoding="utf8")).get(str(kind), {}) if path.exists() else {}
    if kind not in OBJECTS or OBJECTS[kind][0] not in (SOLID, HAZARD) or LOOKS.get(kind) != d.get("frame", "")[:-8] and d.get("frame") != "none":
        return [], []               # its own picture already shows all of it
    out = [(c["frame"][:-4], int(c.get("rot", 0)), c.get("tint") == 0, c.get("z", 1) < 0) for c in d.get("children", []) if c["frame"][:-4] in sprites()]
    return [q[:3] for q in out if q[3]], [q[:3] for q in out if not q[3]]


class Scene:
    """A level that can be drawn from any place."""

    def __init__(self, number):
        self.level = Level(number)
        items, objects = [], raw_objects(number)
        moves = first_moves(objects)
        for o in objects:
            kind = int(o["1"])
            if kind not in LOOKS or not any(parts(kind)) and LOOKS[kind] + "_001" not in sprites() and LOOKS[kind] + "_front_001" not in sprites():
                continue
            x, y, wide, tall = placed(o, moves)
            items.append((x, y, kind, o.get("4") == "1", o.get("5") == "1", round(float(o.get("6", 0))) % 360,
                          wide if abs(wide - tall) < 0.01 else (round(wide, 2), round(tall, 2))))
        items.sort(key=lambda i: (i[2] not in BEHIND, i[2] in OBJECTS and OBJECTS[i[2]][0] not in (SOLID, HAZARD), i[0]))
        self.items = items
        self.x = np.array([i[0] for i in items])
        self.known = self.level.boxes
        # places with objects that nobody has labelled are of no use
        self.strange = np.sort([p[0] for v in self.level.unknown.values() for p in v])

    def usable(self, x, left=230, right=360):
        i = np.searchsorted(self.strange, x - left)
        return i == len(self.strange) or self.strange[i] > x + right

    def picture(self, x, floor, rng, row=None, mask=None, saws=(), more=(), small=False):
        """The 640 x 360 picture with the player at x and the floor at a row of the full-size picture.

        row = the player's row, for a series of pictures: give each one a new rng with the same seed.
        mask = other looks, see disguise(); saws = extra saw blades: x, height, name, size, colour;
        more = extra things, see additions().
        """
        back, ground = backdrops("bg"), backdrops("ground")
        bg = back[0 if rng.random() < 0.6 else rng.integers(len(back))]     # older levels all share the first one
        shade = colour(rng, 0.75, 1.0, 205) if rng.random() < 0.65 else colour(rng, 0.15)     # most levels are bright
        canvas = tinted(tiled(bg, x * 0.1 * PX + rng.integers(900), rng.integers(250, 331) if rng.random() < 0.8 else rng.integers(331), 360, 640), shade * 255)
        line = floor / 2
        near = np.nonzero(np.abs(self.x - x - 90) < 420)[0]
        tint = np.ones(3, np.float32) if rng.random() < 0.6 else 0.5 + 0.5 * colour(rng, 0.6)
        floor_ink = np.zeros(3, np.float32) + (rng.random() < 0.15)
        pulse, spin = rng.uniform(0.6, 1.25), rng.integers(0, 360)
        shrink, busy, dust = rng.random() < 0.3, rng.random() < 0.85, np.random.default_rng(int(x * 10))
        for ox, oy, kind, fx, fy, turn, size in [*(self.items[i] for i in near), *more]:
            name = LOOKS[kind]
            c, r = ME + (ox - x) * PX, line - oy * PX
            # things slide or fade in at the edges of the screen
            fade = float(np.clip(min(c + 10, 650 - c) / 60, 0, 1))
            if shrink:
                size, fade = tuple(v * max(round(fade, 1), 0.1) for v in size) if isinstance(size, tuple) else size * max(round(fade, 1), 0.1), 1.0
            label = OBJECTS[kind][0] if kind in OBJECTS else -1
            if label == COIN:                           # it turns round, and the ones of other players have two colours
                look = name if kind == 142 or int(ox) % 2 else "secretCoin_2_b_01"
                p, dx, dy = stamp(f"{look}_00{int(x / 20 + ox) % 4 + 1}", fx, fy, turn, size)
                paste(canvas, p, c + dx, r + dy, None, fade)
                continue
            if mask and kind in mask[0]:
                names = mask[0][kind]
                p, dx, dy = stamp(names[int(ox * 7 + oy * 13) // 30 % len(names)] + "_001", fx, fy, turn, size)
                paste(canvas, p, c + dx, r + dy, mask[1] if label == SOLID or kind == 40 else tint, fade)
                continue
            if label == PORTAL and not name.startswith("boost") or kind in (45, 46):
                for part in ("_back_001", "_front_001"):
                    if name + part in sprites():
                        p, dx, dy = stamp(name + part, fx, fy, turn, size)
                        side = -3 * PX if part == "_back_001" else PX
                        a = np.radians(turn)
                        paste(canvas, p, c + dx + side * np.cos(a) * (-1 if fx else 1), r + dy + side * np.sin(a), None, fade)
                a, way = np.radians(turn), -1 if fx else 1
                if busy and name + "_extra_001" in sprites():       # the sign that tells what it does
                    for part, spun in (("_extra_001", turn), ("_extra_2_001", 0)):
                        p, dx, dy = stamp(name + part, fx if part == "_extra_001" else False, fy, spun, size)
                        paste(canvas, p, c + 14 * way * np.cos(a), r + 14 * way * np.sin(a), None, fade)
                if busy:
                    n = dust.integers(6, 30)
                    u, v = dust.triangular(-45, 0, 8, n) * way, dust.uniform(-32, 32, n)
                    self.sparks(canvas, c + u * np.cos(a) - v * np.sin(a), r + u * np.sin(a) + v * np.cos(a), own_colour(name + "_front_001"), fade, dust)
                continue
            big = pulse if name.startswith(("ring", "gravring")) else 0.8 * pulse if name.startswith("d_ball") else 1
            big = tuple(round(v * big, 1) for v in size) if isinstance(size, tuple) else round(size * big, 1)
            if name.startswith("d_wheel"):
                turn = (turn + spin) % 360
            if kind == 40:                              # its dark inside is a picture of its own
                p, dx, dy = stamp(name + "_color_001", fx, fy, turn, big)
                paste(canvas, p, c + dx, r + dy, np.zeros(3, np.float32), fade)
            own = None if label >= PORTAL or kind in (142, 1329) else (tint if kind not in BEHIND or kind in (5, 73, 94) else shade * 1.6)
            behind, front = parts(kind)
            for part, more_turn, black in behind:
                p, dx, dy = stamp(part, fx, fy, (turn + (-more_turn if fx != fy else more_turn)) % 360, big)
                paste(canvas, p, c + dx, r + dy, np.zeros(3, np.float32) if black else own, fade)
            if name + "_001" in sprites():
                p, dx, dy = stamp(name + "_001", fx, fy, turn, big)
            if kind in (9, 61):                         # the spiky floor is drawn in black
                paste(canvas, p, c + dx, r + dy, floor_ink, fade)
                continue
            if name + "_001" in sprites():
                paste(canvas, p, c + dx, r + dy, own, fade)
            for part, more_turn, black in front:
                q, dx, dy = stamp(part, fx, fy, (turn + (-more_turn if fx != fy else more_turn)) % 360, big)
                paste(canvas, q, c + dx, r + dy, np.zeros(3, np.float32) if black else own, fade)
            if label == ORB and busy:
                n = dust.integers(4, 14)
                far, a = dust.uniform(9, 26, n), dust.uniform(0, 2 * np.pi, n)
                self.sparks(canvas, c + far * np.cos(a), r + far * np.sin(a), own_colour(name + "_001"), fade, dust)
            elif label == PAD and busy:
                n, a = dust.integers(6, 26), np.radians(turn)
                u, v = dust.uniform(-17, 17, n), dust.triangular(-48, -4, 0, n) * (-1 if fy else 1)
                self.sparks(canvas, c + u * np.cos(a) - v * np.sin(a), r + u * np.sin(a) + v * np.cos(a), own_colour(name + "_001"), fade, dust)
            if kind in (15, 16, 17):                    # a glowing ball on a pole: looks a bit like an orb
                ball, _, _ = stamp("rod_ball_02_001", False, False, 0, round(pulse * 0.55, 1))
                up = p.shape[0] / 2 + 5 * PX
                paste(canvas, ball, c, r - (-up if fy else up), shade * 1.6 + 0.3, fade)
        for ox, oy, name, size, ink in saws:
            p, dx, dy = stamp(name + "_001", False, False, spin, size)
            paste(canvas, p, ME + (ox - x) * PX + dx, line - oy * PX + dy, ink)
        b, g, r = cv2.split(canvas)                     # white edges glow
        bright = cv2.threshold(cv2.min(cv2.min(b, g), r) - 200, 0, 0, cv2.THRESH_TOZERO)[1]
        glow = cv2.GaussianBlur(bright, (0, 0), 2.5) * np.float32(rng.uniform(1, 5))
        canvas = cv2.merge((b + glow, g + glow, r + glow))
        top = max(int(round(line)), 0)
        if top < 360:
            soil = tiled(ground[rng.integers(len(ground))], x * PX, 0, 360 - top, 640)
            soil = soil * SOIL + soil.mean() * (1 - SOIL)       # the game shades it, so its pattern is faint
            canvas[top:] = tinted(soil, colour(rng, 0.25) * 255)
            canvas[top:top + 1] = 255
        if row is None and rng.random() < 0.5:
            self.trail(canvas, rng)
        self.player(canvas, rng, row, small or row is None and rng.random() < 0.2)
        if row is not None:
            rng = np.random.default_rng(int(x * 10))    # sparks do not stand still
        # what follows the player and bursts around it is not part of the level
        for _ in range(rng.integers(0, 14)):
            c, r, n = ME - rng.uniform(-30, 90), rng.uniform(20, 340), rng.integers(1, 4)
            cv2.rectangle(canvas, (int(c), int(r)), (int(c) + int(n), int(r) + int(n)), (colour(rng, 0.7) * 255).tolist(), -1)
        return cv2.convertScaleAbs(canvas)


    @staticmethod
    def sparks(canvas, xs, ys, ink, fade, rng):
        """Small bright squares, like the ones that come out of pads, rings and portals."""
        for c, r in zip(xs, ys):
            n, light = int(rng.integers(1, 5)), rng.uniform(0.3, 1.0) * fade
            c, r = int(c), int(r)
            if 0 <= c < 636 and 0 <= r < 356:
                spot = canvas[r:r + n, c:c + n]
                spot *= 1 - light
                spot += ink * 255 * light

    @staticmethod
    def trail(canvas, rng):
        """A coloured ribbon or fading copies behind the player."""
        r, dark, tint = rng.uniform(40, 320), canvas.copy(), (colour(rng, 0.7) * 255).tolist()
        xs = ME - np.arange(0, 130, 10)
        ys = r + rng.uniform(-60, 60) * np.sin(np.linspace(0, rng.uniform(1, 4), len(xs)))
        if rng.random() < 0.5:
            cv2.polylines(dark, [np.int32(np.stack([xs, ys], 1))], False, tint, int(rng.integers(2, 9)))
        else:
            for c, q in zip(xs[1::2], ys[1::2]):
                cv2.polylines(dark, [np.int32(cv2.boxPoints(((float(c), float(q)), (24, 24), rng.uniform(0, 90))))], True, tint, int(rng.integers(1, 5)))
        light = np.zeros((1, 640, 1), np.float32)
        light[0, max(int(ME) - 130, 0):int(ME), 0] = np.linspace(0, rng.uniform(0.3, 0.9), int(ME) - max(int(ME) - 130, 0))
        canvas += (dark - canvas) * light

    @staticmethod
    def player(canvas, rng, row=None, small=False):
        """Something square and colourful where the player would be."""
        r, size, turn = rng.uniform(40, 320), rng.uniform(14, 17), rng.uniform(0, 90)
        r, size = r if row is None else row / 2, size * 0.6 if small else size
        for share, ink in ((1.0, np.zeros(3)), (0.88, colour(rng, 0.7)), (0.5, np.zeros(3)), (0.35, colour(rng, 0.7))):
            corners = cv2.boxPoints(((ME, r), (2 * size * share, 2 * size * share), turn))
            cv2.fillPoly(canvas, [np.int32(np.round(corners))], (ink * 255).tolist())


def gloom(picture, rng):
    """The same picture in a very dark level: little light, mostly in one colour, and black edges."""
    ink = rng.uniform(0.08, 0.45) * (0.35 + 0.65 * colour(rng, 0.9)) / 0.7
    r, c = np.ogrid[:picture.shape[0], :picture.shape[1]]
    edge = np.maximum(abs(r / picture.shape[0] - 0.5), abs(c / picture.shape[1] - 0.5)) * 2
    light = 1 - rng.uniform(0, 0.8) * np.clip(edge, 0, 1) ** 2
    return cv2.convertScaleAbs(picture * light[..., None] * ink)


def some(job):
    """Pictures and labels of random places in one level, ready for training."""
    from see import ready, truth
    number, many, seed, disguised = job
    cv2.setNumThreads(1)
    rng, scene, out = np.random.default_rng([seed, number]), Scene(number), []
    for _ in range(many * 20):
        if len(out) == many:
            break
        x = rng.uniform(0, scene.level.end - 340)
        if not scene.usable(x):
            continue
        near = scene.known[(scene.known[:, 3] > x - 100) & (scene.known[:, 1] < x + 330)]
        if not len(near):
            continue
        # the camera rests at the floor, or is up where the level goes on
        up = 0.0 if rng.random() < 0.35 else rng.uniform(0, max(near[:, 4].max() - 120, 0) + 1)
        floor = 514.7 + 2.25 * up
        known, mask, saws, more = scene.known, None, [], []
        if rng.random() < disguised:
            mask = disguise(rng)
            for _ in range(rng.integers(1, 5) if rng.random() < 0.3 else 0):
                name = str(rng.choice(alike(SAWS, 30, 200)))
                size, sx, sy = round(rng.uniform(0.5, 1.2), 1), x + rng.uniform(-60, 330), up + rng.uniform(0, 260)
                wide = max(sprites()[name + "_001"][0].shape[:2]) / 4 * size        # half its width in units
                if ((abs((known[:, 1] + known[:, 3]) / 2 - sx) < wide + 30) & (abs((known[:, 2] + known[:, 4]) / 2 - sy) < wide + 50)
                        & (known[:, 0] >= PORTAL)).any():
                    continue                    # not on top of a portal, pad or ring
                saws.append((sx, sy, name, size, 0.4 + 0.6 * colour(rng, 0.5)))
                part = np.zeros((1, known.shape[1]))
                part[0, :5] = HAZARD, sx - 0.65 * wide, sy - 0.65 * wide, sx + 0.65 * wide, sy + 0.65 * wide
                known = np.vstack([known, part])
        if rng.random() < (0.6 if mask else 0.35):
            more, boxes = additions(rng, known, x, up)
            known = np.vstack([known, *boxes])
        picture = scene.picture(x, floor, rng, mask=mask, saws=saws, more=more)
        if rng.random() < 0.2:                  # some levels are almost black
            picture = gloom(picture, rng)
        out.append((ready(picture), truth(known, x, floor)))
    return out


def many(levels, count, seed=0, workers=6, disguised=0.0):
    """About count drawn pictures and their labels, spread over the levels.

    disguised = share of pictures where the blocks and spikes get other looks, with some saw blades.
    """
    jobs = [(n, max(count // len(levels) // 4, 1), seed + k, disguised) for n in levels for k in range(4)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [[np.stack(v) for v in zip(*part)] for part in pool.map(some, jobs) if part]
    n, out = sum(len(p[0]) for p in parts), []
    for i in range(2):                          # never everything twice in memory
        out.append(np.empty((n, *parts[0][i].shape[1:]), np.uint8))
        at = 0
        for p in parts:
            out[i][at:at + len(p[i])] = p[i]
            at, p[i] = at + len(p[i]), None
    return tuple(out)


def layouts(hold=()):
    """Every level file there is: the main levels and the copies made by online.py."""
    from levels import ONLINE
    files = [*(ART / "levels").glob("*.txt"), *ONLINE.glob("*.txt")]
    numbers = [int(f.stem) for f in files if f.stem.isdigit() and not 100 <= int(f.stem) < 10000]
    # the newest levels are made of glow and see-through layers, which are not drawn here the way they look
    return sorted(n for n in set(numbers) - set(hold) if max(int(o["1"]) for o in raw_objects(n)) < 1000)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("level", type=int)
    a.add_argument("--x", type=float, default=1000)
    a.add_argument("--floor", type=float, default=514.7)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="scene.png")
    a = a.parse_args()
    cv2.imwrite(a.out, Scene(a.level).picture(a.x, a.floor, np.random.default_rng(a.seed)))
