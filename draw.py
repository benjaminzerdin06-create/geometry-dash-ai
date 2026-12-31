"""Draws levels in the game's own style, as extra training pictures for the second AI's eyes.

    python draw.py 11 --x 3000 --out scene.png

The real game shows about one level a minute and every spot has to be labelled afterwards. Here a
level is drawn from its file with the pictures in your own copy of the game, from any place and
in random colours, and the labels are known exactly. The game's files are only read.
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from levels import GAME, HAZARD, OBJECTS, PAD, PORTAL, SOLID, Level, raw_objects

PX = 1.125                      # pixels per unit in a half-size (640 x 360) picture
ME = 469.5 / 2                  # the player's column
ART = GAME / "Resources"

# object number: its picture. Where several blocks look alike, any of them teaches the same.
LOOKS = {1: "square_01", 2: "square_02", 3: "square_03", 4: "square_04", 5: "square_05", 6: "square_06", 7: "square_07",
         8: "spike_01", 39: "spike_02", 103: "spike_03", 9: "pit_01", 61: "pit_04", 10: "portal_01", 11: "portal_02",
         12: "portal_03", 13: "portal_04", 45: "portal_05", 46: "portal_06", 47: "portal_07",
         35: "bump_01", 140: "bump_03", 67: "gravbump_01", 36: "ring_01", 141: "ring_02", 84: "gravring_01",
         40: "plank_01", 62: "square_b_01", 65: "square_b_04", 66: "square_b_05", 68: "square_b_06",
         69: "square_f_01", 70: "square_f_02", 71: "square_f_03", 72: "square_f_05", 73: "square_c_05", 74: "square_f_06",
         75: "square_f_07", 83: "square_08", 90: "square_g_08", 91: "square_g_09", 92: "square_g_10", 93: "square_g_03",
         94: "square_g_05", 95: "square_g_06", 96: "square_g_07", 15: "rod_01", 16: "rod_02", 17: "rod_03",
         18: "d_spikes_01", 19: "d_spikes_02", 20: "d_spikes_03", 21: "d_spikes_04", 41: "chain_01", 48: "d_cloud_01",
         49: "d_cloud_02", 50: "d_ball_01", 51: "d_ball_02", 52: "d_ball_03", 53: "d_ball_04", 54: "d_ball_05",
         60: "d_ball_06", 106: "d_link_01", 107: "d_wheel_01", 142: "secretCoin_01"}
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
    return {**sheet("GJ_GameSheet-hd"), **sheet("GJ_GameSheet02-hd")}


@lru_cache(4096)
def stamp(name, flip_x, flip_y, turn, size):
    """A picture at the right size and angle, and where its middle belongs compared to the object's."""
    p, (ox, oy) = sprites()[name]
    p = cv2.resize(p, None, fx=PX / 2 * size, fy=PX / 2 * size, interpolation=cv2.INTER_AREA)
    ox, oy = ox * PX / 2 * size, oy * PX / 2 * size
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


def colour(rng, low=0.2, high=1.0):
    """A random strong colour, as the game's levels have."""
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(120, 256), int(255 * rng.uniform(low, high))]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


@lru_cache(None)
def backdrops(kind):
    """The game's backgrounds or grounds, in grey and at half size."""
    files = sorted(ART.glob("game_bg_*_001-hd.png" if kind == "bg" else "groundSquare_*_001-hd.png"))[:20]
    out = []
    for f in files:
        p = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if p is not None:
            p = cv2.resize(p, None, fx=PX / 2, fy=PX / 2, interpolation=cv2.INTER_AREA)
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


class Scene:
    """A level that can be drawn from any place."""

    def __init__(self, number):
        self.level = Level(number)
        items = []
        for o in raw_objects(number):
            kind = int(o["1"])
            if kind not in LOOKS or LOOKS[kind] + "_001" not in sprites() and LOOKS[kind] + "_front_001" not in sprites():
                continue
            items.append((float(o["2"]), float(o["3"]), kind, o.get("4") == "1", o.get("5") == "1",
                          round(float(o.get("6", 0))) % 360, float(o.get("32", 1))))
        items.sort(key=lambda i: (i[2] not in BEHIND, i[2] in OBJECTS and OBJECTS[i[2]][0] not in (SOLID, HAZARD), i[0]))
        self.items = items
        self.x = np.array([i[0] for i in items])
        self.known = self.level.boxes
        # places with objects that nobody has labelled are of no use
        self.strange = np.sort([p[0] for v in self.level.unknown.values() for p in v])

    def usable(self, x, left=230, right=360):
        i = np.searchsorted(self.strange, x - left)
        return i == len(self.strange) or self.strange[i] > x + right

    def picture(self, x, floor, rng, row=None):
        """The 640 x 360 picture with the player at x and the floor at a row of the full-size picture.

        row = the player's row, for a series of pictures: give each one a new rng with the same seed.
        """
        back, ground = backdrops("bg"), backdrops("ground")
        bg = back[0 if rng.random() < 0.6 else rng.integers(len(back))]     # older levels all share the first one
        shade = colour(rng, 0.25)
        canvas = tinted(tiled(bg, x * 0.1 * PX + rng.integers(900), rng.integers(200), 360, 640), shade * 255)
        line = floor / 2
        near = np.nonzero(np.abs(self.x - x - 90) < 420)[0]
        tint = np.ones(3, np.float32) if rng.random() < 0.6 else 0.5 + 0.5 * colour(rng, 0.6)
        floor_ink = np.zeros(3, np.float32) + (rng.random() < 0.15)
        pulse, spin = rng.uniform(0.75, 1.25), rng.integers(0, 360)
        for i in near:
            ox, oy, kind, fx, fy, turn, size = self.items[i]
            name = LOOKS[kind]
            c, r = ME + (ox - x) * PX, line - oy * PX
            # things slide or fade in at the edges of the screen
            fade = float(np.clip(min(c + 10, 650 - c) / 60, 0, 1))
            label = OBJECTS[kind][0] if kind in OBJECTS else -1
            if label == PORTAL or kind in (45, 46):
                for part in ("_back_001", "_front_001"):
                    if name + part in sprites():
                        p, dx, dy = stamp(name + part, fx, fy, turn, size)
                        side = -10 * PX if part == "_back_001" else 0
                        a = np.radians(turn)
                        paste(canvas, p, c + dx + side * np.cos(a) * (-1 if fx else 1), r + dy + side * np.sin(a), None, fade)
                continue
            big = size * (pulse if name.startswith(("ring", "gravring", "d_ball")) else 1)
            if name.startswith("d_wheel"):
                turn = (turn + spin) % 360
            p, dx, dy = stamp(name + "_001", fx, fy, turn, round(big, 1))
            if kind in (9, 61):                         # the spiky floor is drawn in black
                paste(canvas, p, c + dx, r + dy, floor_ink, fade)
                continue
            own = None if label >= PORTAL or kind == 142 else (tint if kind not in BEHIND or kind in (5, 73, 94) else shade * 1.6)
            paste(canvas, p, c + dx, r + dy, own, fade)
            if kind in (15, 16, 17):                    # a glowing ball on a pole: looks a bit like an orb
                ball, _, _ = stamp("rod_ball_02_001", False, False, 0, round(pulse * 0.55, 1))
                up = p.shape[0] / 2 + 5 * PX
                paste(canvas, ball, c, r - (-up if fy else up), shade * 1.6 + 0.3, fade)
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
        self.player(canvas, rng, row)
        if row is not None:
            rng = np.random.default_rng(int(x * 10))    # sparks do not stand still
        # what follows the player and bursts around it is not part of the level
        for _ in range(rng.integers(0, 14)):
            c, r, n = ME - rng.uniform(-30, 90), rng.uniform(20, 340), rng.integers(1, 4)
            cv2.rectangle(canvas, (int(c), int(r)), (int(c) + int(n), int(r) + int(n)), (colour(rng, 0.7) * 255).tolist(), -1)
        return cv2.convertScaleAbs(canvas)


    @staticmethod
    def player(canvas, rng, row=None):
        """Something square and colourful where the player would be."""
        r, size, turn = rng.uniform(40, 320), rng.uniform(14, 17), rng.uniform(0, 90)
        r = r if row is None else row / 2
        for share, ink in ((1.0, np.zeros(3)), (0.88, colour(rng, 0.7)), (0.5, np.zeros(3)), (0.35, colour(rng, 0.7))):
            corners = cv2.boxPoints(((ME, r), (2 * size * share, 2 * size * share), turn))
            cv2.fillPoly(canvas, [np.int32(np.round(corners))], (ink * 255).tolist())


def some(job):
    """Pictures and labels of random places in one level, ready for training."""
    from see import ready, truth
    number, many, seed = job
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
        out.append((ready(scene.picture(x, floor, rng)), truth(scene.known, x, floor)))
    return out


def many(levels, count, seed=0, workers=6):
    """About count drawn pictures and their labels, spread over the levels."""
    jobs = [(n, max(count // len(levels) // 4, 1), seed + k) for n in levels for k in range(4)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for part in pool.map(some, jobs) for p in part]
    return np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])


def layouts(hold=()):
    """Every level file there is: the main levels and the copies made by online.py."""
    from levels import ONLINE
    files = [*(ART / "levels").glob("*.txt"), *ONLINE.glob("*.txt")]
    numbers = [int(f.stem) for f in files if f.stem.isdigit() and not 100 <= int(f.stem) < 10000]
    return sorted(set(numbers) - set(hold))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("level", type=int)
    a.add_argument("--x", type=float, default=1000)
    a.add_argument("--floor", type=float, default=514.7)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="scene.png")
    a = a.parse_args()
    cv2.imwrite(a.out, Scene(a.level).picture(a.x, a.floor, np.random.default_rng(a.seed)))
