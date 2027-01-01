"""The second AI learns from its own attempts, like a person does.

    python learn.py LEVEL MAP.npz       # test it in the simulator

It keeps the buttons that worked, and after a crash it goes back a little and plans the last
part again. Every attempt also corrects its map: where it crashed there must be something
deadly, and where it passed safely there can't be.
"""
import sys
import time

import numpy as np

from levels import HAZARD, PAD, PORTAL, SOLID, Level
from look import AHEAD, EVERY, decide_seen
from memory import seat, settle
from sim import BALL, FLIP, FRAME, HZ, MODE, SHIP, SMALL, SPEED, VY, Y, index, plan, start_state, step

BACK = 200.0                    # units before a crash where planning starts again
MOST = 6.0, 3.0, 1.5, 0.0       # how much bigger than it looks a spike may get by crashing into it


def near(boxes, x, y, reach=27):
    """The spikes close to a place."""
    return ((boxes[:, 0] == HAZARD) & (boxes[:, 1] < x + reach) & (boxes[:, 3] > x - reach)
            & (boxes[:, 2] < y + reach) & (boxes[:, 4] > y - reach))


class Experience:
    def __init__(self, boxes, sure):
        self.boxes, self.sure = boxes, sure
        self.rng = np.random.default_rng(0)
        self.deaths = []                    # x, y of every crash
        self.safe = np.zeros((0, 3))        # x, y passed alive, and half the player's size there
        self.maybe = []                     # x, y, attempt of every unexpected throw
        self.hard = 0.0                     # only from here on; before that there is a way that worked
        self.harmless = []                  # where very low spikes turned out to be only decoration, see tame
        self.known = 0, 0                   # how many pads and portals it knew when this attempt began
        self.most = MOST[0]                 # less when there would be no way through
        self.pads = []                      # jump pads it noticed because it was thrown up
        self.floors = []                    # left, right, top of blocks it noticed because it stood on them
        self.bumps, self.blocks = [], []    # where it ran flat just before a crash, and the blocks that must be there
        self.portals = []                   # portals it noticed because it moved differently
        self.turns = []                     # x, y, action, attempt of every time that this happened
        self.stood = []                     # x, y in this attempt where it stood on nothing, half its size
        self.halls = []                     # x, mode, floor: how high the floor of a ship or ball part really is

    def doubt(self, boxes, x, share):
        """Leaves out some of the things around x at random: they might not really be there."""
        near = (boxes[:, 0] <= HAZARD) & (boxes[:, 3] > x - 150) & (boxes[:, 1] < x + 350)
        return boxes[~(near & (self.rng.random(len(boxes)) < share))]

    def tiny(self, boxes):
        """The very low spikes. Real ones are higher, but decoration on the ground often looks like these."""
        return (boxes[:, 0] == HAZARD) & (boxes[:, 4] - boxes[:, 2] < 8) & (boxes[:, 3] - boxes[:, 1] < 26)

    def tame(self, boxes):
        """Finds out whether the very low spikes of this level are only decoration.

        They are when the player ran through several of them unharmed, and crashes at them are rare
        or have another reason. boxes = the map of everything seen so far, without corrections.
        """
        low, died, lived, ran = self.tiny(boxes), 0, 0, []
        tall = boxes[(boxes[:, 0] == HAZARD) & ~low]
        for b in boxes[low]:
            a, z = np.searchsorted(self.safe[:, 0], (b[1] - 8, b[3] + 8))
            y, half = self.safe[a:z, 1], self.safe[a:z, 2]
            if ((y - half + 2 < b[4]) & (y + half - 2 > b[2])).any():
                lived += 1
                ran.append(b[1])
            elif any(b[1] - 22 < x < b[3] + 22 and y - 22 < b[4] and y + 22 > b[2] and not near(tall, x, y).any() for x, y in self.deaths):
                died += 1
        self.harmless = ran if lived >= 4 and lived >= died else []      # pits elsewhere can look the same
        return lived, died

    def fix(self, boxes):
        """The map with everything the attempts have proved wrong taken out, and crashes added."""
        if len(self.harmless):
            # only around places where it ran over them, and not where it crashed
            low = self.tiny(boxes) & (abs(boxes[:, 1:2] - np.array(self.harmless)[None]).min(1) < 400)
            for x, y in self.deaths:
                low &= (boxes[:, 1] > x + 25) | (boxes[:, 3] < x - 25) | (boxes[:, 2] > y + 25)
            boxes = boxes[~low]
        out, there = boxes, boxes[boxes[:, 0] == SOLID]
        floors = [[SOLID, l, top - 14, r, top, 0, top - 7] for l, r, top in
                  self.floors + [(x // 30 * 30, x // 30 * 30 + 30, y - half) for x, y, half in self.stood]
                  if not ((abs(there[:, 4] - top) < 6) & (there[:, 1] < r - 5) & (there[:, 3] > l + 5)).any()]
        gates = [p for p in self.portals if not ((out[:, 0] == PORTAL) & (out[:, 5] == p[5]) & (abs(out[:, 1] - p[1]) < 60)
                                                 & (abs(out[:, 2] - p[2]) < 60)).any()]
        held = []
        for b in self.blocks:                   # unless the map shows that side of it too
            side, at = (2, b[2]) if b[7] > 0 else (4, b[4])
            if not ((abs(there[:, side] - at) < 6) & (there[:, 1] < b[1] + 6) & (there[:, 3] > b[3] - 6)).any():
                held.append(b[:7])
        if floors or gates or held:
            out = np.vstack([out, *floors, *gates, *held])
            out = out[np.argsort(out[:, 1], kind="stable")]
        for x, mode, floor in self.halls:
            i = (out[:, 0] == PORTAL) & (out[:, 5] == mode) & (out[:, 1] > x - 75) & (out[:, 1] < x + 45)
            if i.any():
                out = out.copy()
                out[i, 6] = floor + (120 if mode == BALL else 150) + 15
        if len(self.safe):
            sx, sy, sh = self.safe.T
            keep, out = np.ones(len(out), bool), out.copy()
            for i, b in enumerate(out):
                if b[0] > SOLID and b[0] != HAZARD:
                    continue
                a, z = np.searchsorted(sx, (b[1] - 15, b[3] + 15))
                if a == z:
                    continue
                x, y, half = sx[a:z], sy[a:z], sh[a:z]
                r = half * (0.6 if b[0] == HAZARD else 0.27)     # touching a spike kills; a block only from inside
                side = r if b[0] == HAZARD else -2.0   # dropping off the end of a platform is not going through it
                inside = (x + side > b[1]) & (x - side < b[3]) & (y + r > b[2]) & (y - r < b[4])
                # a block stays if the player stood on it, or hung under it, more often than it was inside
                on = (np.minimum(abs(y - half - b[4]), abs(y + half - b[2])) < 3).sum() if b[0] == SOLID else 0
                keep[i] = inside.sum() <= on
                if keep[i] and b[0] == HAZARD and not any(abs(d[0] - b[1]) < 60 and abs(d[1] - b[6]) < 60 for d in self.deaths):          # passed closely: it cannot reach into where the player was
                    for px, py, e in zip(x, y, half - 2):
                        l, d, r1, u = out[i, 1:5]
                        into = np.array([px + e - l, py + e - d, r1 - px + e, u - py + e])
                        if into.min() > 0:
                            j = int(into.argmin())
                            if into[j] < 5:
                                out[i, 1 + j] += into[j] if j < 2 else -into[j]
            out = out[keep]
        seen = out[out[:, 0] == PAD]            # a pad on the map explains it already
        pads = [p for p in self.pads if not ((abs(seen[:, 1] - p[1]) < 45) & (abs(seen[:, 2] - p[2]) < 50)).any()]
        if pads:
            out = np.vstack([out, pads])
            out = out[np.argsort(out[:, 1], kind="stable")]
        new, plain = [], out
        for x, y in self.deaths:
            if self.slid(out, x, y):
                continue
            if self.puzzling(out, x, y):
                # what it hit was in front of it, but how high that reaches is a guess: when that
                # leaves no way through, only heights close to this one are forbidden
                tall = 2.5 * (self.most if x >= self.hard else MOST[0]) - 9
                mark = [HAZARD, x + 8, y - tall, x + 14, y + tall, 0, y]
                if not self.passed(mark):
                    new.append(mark)
            elif not near(out, x, y).any():     # it clipped a block: that way is too low, or too high
                b = out[(out[:, 0] == SOLID) & (out[:, 1] < x + 27) & (out[:, 3] > x)]
                b = b[(b[:, 2] < y + 22) & (b[:, 4] > y - 22)]
                if len(b):
                    side = -1 if (b[:, 2] + b[:, 4]).mean() < 2 * y else 1
                    mark = [HAZARD, x + 12, y + side * 11 - 4, x + 18, y + side * 11 + 4, 0, y]
                    if not self.passed(mark):
                        new.append(mark)
            else:                               # it cut too close to something: keep further away from that
                close = near(out, x, y)
                small = close & (out[:, 3] - out[:, 1] < 26)
                out = out.copy() if close.any() else out
                out[small, 1] -= 3
                out[small, 3] += 3
                out[close, 4] += 3
                out[close, 2] -= 3
        slid = [(x, y) for x, y in self.deaths if self.slid(out, x, y)]
        new += [m for m in self.repeated() if (self.most or m[1] < self.hard)
                and not any(abs(m[1] - x) < 20 and abs(m[6] - y) < 20 for x, y in slid)]
        if out is not plain:                    # but only so far, and never closing a way that worked
            grown = (out[:, 0] == HAZARD) & (plain[:, 0] == HAZARD)
            most = np.where(plain[grown, 1:2] >= self.hard, self.most, MOST[0])
            out[grown, 1:3] = np.maximum(out[grown, 1:3], plain[grown, 1:3] - most)
            out[grown, 3:5] = np.minimum(out[grown, 3:5], plain[grown, 3:5] + most)
            for i in np.nonzero((out != plain).any(1))[0]:
                if self.passed(out[i]):
                    out[i] = plain[i]
        if new:                                 # crashes are certain, so they are added last
            out = np.vstack([out, new])
            out = out[np.argsort(out[:, 1], kind="stable")]
        return out

    def slid(self, boxes, x, y):
        """Was it held by a block it did not know, and slid along that into a spike? Then nothing else was wrong."""
        for b in self.blocks:
            edge = b[2] if b[7] > 0 else b[4]
            if b[1] - 10 < x < b[3] + 30 and abs(y + b[7] * 15 - edge) < 14:
                return bool(((boxes[:, 0] == HAZARD) & (boxes[:, 1] > x) & (boxes[:, 1] < x + 45)
                             & (boxes[:, 2] < y + 22) & (boxes[:, 4] > y - 22)).any())
        return False

    def passed(self, b):
        """True if an attempt went through this box alive."""
        if not len(self.safe):
            return False
        a, z = np.searchsorted(self.safe[:, 0], (b[1] - 14, b[3] + 14))
        y, r = self.safe[a:z, 1], self.safe[a:z, 2] - 1
        return bool(((y + r > b[2]) & (y - r < b[4])).any())

    def repeated(self):
        """Places where it crashed at least twice, as something deadly, whatever the map shows there.

        Where a crash was noticed differs by some 25 units, so some of these attempts seem to have
        survived where others crashed. Only getting further than all of them counts as passing.
        """
        marks, left = [], sorted(self.deaths)
        while left:
            x, y = left[0]
            group = [d for d in left if d[0] < x + 26 and abs(d[1] - y) < 26]
            left = [d for d in left if d not in group]
            if len(group) < 2:
                continue
            x, y = np.median(group, 0)
            tall, last = min(2 + 2 * len(group), 10), max(d[0] for d in group) + 4
            a, z = np.searchsorted(self.safe[:, 0], (last, last + 20))
            if not (abs(self.safe[a:z, 1] - y) < tall + 8).any():
                marks.append([HAZARD, x + 8, y - tall, x + 14, y + tall, 0, y])
        return marks

    def rethink(self, boxes, x):
        """After crashes in one place again and again: forgets a portal or pad it only concluded, if that closes the way.

        boxes = the map as it was seen. Returns what was forgotten.
        """
        def open_without(gone):
            kept = self.portals, self.pads
            self.portals, self.pads = [p for p in kept[0] if p not in gone], [p for p in kept[1] if p not in gone]
            ok = plan(self.fix(boxes), x + 200, keep=600)[2]
            self.portals, self.pads = kept
            return ok
        guesses = [p for p in [*self.portals, *self.pads] if x - 900 < p[1] < x + 50]
        if not guesses or open_without([]):
            return []
        for gone in [*([p] for p in guesses), guesses]:
            if open_without(gone):
                self.portals, self.pads = [p for p in self.portals if p not in gone], [p for p in self.pads if p not in gone]
                return gone
        return []

    def puzzling(self, boxes, x, y):
        """True for a crash that nothing on the map explains, at a place never passed alive."""
        b = boxes[(boxes[:, 0] <= HAZARD) & (boxes[:, 1] < x + 27) & (boxes[:, 3] > x - 27)]
        if near(boxes, x, y).any():
            return False
        wall = b[b[:, 0] == SOLID]
        if ((wall[:, 2] < y + 14) & (wall[:, 4] > y - 14)).any():
            return False
        if len(self.safe):
            a, z = np.searchsorted(self.safe[:, 0], (x, x + 20))
            if (abs(self.safe[a:z, 1] - y) < 12).any():
                return False
        return True

    def bounce(self, x, y, speed, flipped, falls=False, boxes=None, half=15.0):
        """Thrown up at x, y without pressing: there must be a jump pad here.

        falls = it came down onto the pad; boxes = the map, to see what the pad could lie on.
        """
        kind = min(((16.0, 0), (10.4, 1)), key=lambda q: abs(q[0] - speed))[1]
        if x < 100 or any(abs(p[1] - x) < 40 and abs(p[6] - y) < 30 for p in self.pads):
            return
        # it could be a mistake: only believe it when a second attempt was thrown up here too
        before = [q for q in self.maybe if abs(q[0] - x) < 25 and abs(q[1] - y) < 25]
        self.maybe.append((x, y, len(self.deaths)))
        if not any(q[2] != len(self.deaths) for q in before):
            return
        edge = y + half if flipped else y - half
        # the player's front touches a pad half a block before the player's middle gets there, but
        # when it falls onto one, the pad is somewhere below it, on a tile with something to lie on
        left = x + half - 0.5
        if falls:
            tiles = sorted({x // 30, (x - 14) // 30, (x + 14) // 30}, key=lambda q: abs(q * 30 + 15 - x))
            if boxes is not None and edge > 8:
                b = boxes[boxes[:, 0] == SOLID]
                b = b[abs((b[:, 2] if flipped else b[:, 4]) - edge) < 9]
                tiles = [q for q in tiles if ((b[:, 1] < q * 30 + 15) & (b[:, 3] > q * 30 + 15)).any()] or tiles
            left = tiles[0] * 30 + 2.5
        pad = settle(left, edge - 2, left + 25, edge + 2)
        if boxes is not None:
            pad = seat(*pad, boxes[boxes[:, 0] == SOLID])
        self.pads.append([PAD, *pad, kind, edge])

    def measured(self, x, mode, floor):
        """The part that began at x has its floor at this height."""
        self.halls = [h for h in self.halls if abs(h[0] - x) > 60 or h[1] != mode] + [[x, mode, floor]]

    def changed(self, x, y, action, last=None):
        """It moves differently since about x, y: it went through a portal that it did not see.

        last = the last portal it knows about. Often there are two in the same place.
        """
        self.turns.append((x, y, action, len(self.deaths)))
        if last is not None and -40 < x - last[1] < 300 and last[5] // 10 != action // 10:
            gate = [PORTAL, *last[1:5], action, last[6]]
        elif any(abs(t[0] - x) < 60 and abs(t[1] - y) < 60 and t[2] == action and t[3] != len(self.deaths) for t in self.turns):
            gate = [PORTAL, x - 17, y - 43, x + 17, y + 43, action, y]      # it happened here before
        else:
            return
        # it only concluded that there is a portal, and now it moves as if there was none: then that was a mistake
        wrong = [i for i, p in enumerate(self.portals) if p[5] // 10 == action // 10 and p[5] != action and abs(p[1] - gate[1]) < 60]
        if wrong:
            pads, portals = self.known
            self.known = pads, portals - sum(i < portals for i in wrong)
            self.portals = [p for i, p in enumerate(self.portals) if i not in wrong]
            return
        if not any(p[5] == action and abs(p[1] - gate[1]) < 60 for p in self.portals):
            self.portals.append([float(v) for v in gate])

    def unbelieve(self, x):
        """Forgets what this attempt noticed from just before its crash at x on.

        The pieces of an exploding player fly up, which looks like being thrown by a jump pad.
        Call it before the crash is added.
        """
        n, late = len(self.deaths), x - 30
        self.maybe = [q for q in self.maybe if q[2] != n or q[0] < late]
        self.turns = [t for t in self.turns if t[3] != n or t[0] < late]
        self.stood = [q for q in self.stood if q[0] < late]
        pads, portals = self.known
        self.pads = self.pads[:pads] + [p for p in self.pads[pads:] if p[3] < late + 25]
        self.portals = self.portals[:portals] + [p for p in self.portals[portals:] if p[1] < late]

    def begin(self):
        """A new attempt: remembers what was known before it."""
        self.known = len(self.pads), len(self.portals)

    def bump(self, path):
        """Was the player held by something just before the crash that ends this path?

        Blocks that come into view right above or below a fast player are easily missed. It was rising or
        falling steeply and then went on level: after the second time at the same place there is a block.
        """
        q = path[path[:, 0] > path[-1, 0] - 60]
        best = None
        for j in range(4, len(q) - 2):
            a, b = q[max(j - 5, 0):j], q[j:]
            if b[-1, 0] - b[0, 0] < 8 or a[-1, 0] - a[0, 0] < 10:
                continue
            steep, level = np.polyfit(a[:, 0], a[:, 1], 1)[0], np.polyfit(b[:, 0], b[:, 1], 1)[0]
            if abs(steep) > 1.3 and abs(level) < 0.9 and abs(steep - level) > 1.2 and b[:, 1].std() < 5.5 and (best is None or len(b) > best[0]):
                best = len(b), b[0, 0], float(np.quantile(b[:, 1], 0.8 if steep > 0 else 0.2)), 1.0 if steep > 0 else -1.0
        if best is None:
            return
        _, x, y, way = best
        now = x, y, way, len(self.deaths)
        if any(abs(v[0] - x) < 30 and abs(v[1] - y) < 10 and v[2] == way and v[3] != now[3] for v in self.bumps):
            y = float(np.mean([y] + [v[1] for v in self.bumps if abs(v[0] - x) < 30 and abs(v[1] - y) < 10 and v[2] == way]))
            edge = y + way * path[-1, 2]
            if abs(edge - round(edge / 30) * 30) < 8:       # most blocks are on the grid
                edge = round(edge / 30) * 30.0
            low = edge if way > 0 else edge - 14
            if edge > 5:
                self.blocks = [b for b in self.blocks if abs(b[1] - x) >= 30 or abs(b[2] - low) >= 15]
                self.blocks.append([SOLID, x - 3, low, x + 27, low + 14, 0, low + 7, way])
        self.bumps.append(now)

    def add(self, path, crashed):
        """path: x, y and half the player's size for every step of an attempt."""
        path = np.asarray(path)
        for x, y, half in self.stood:                 # how far did it stand there?
            flat = abs(path[:, 1] - y) < 2.5
            i = a = z = int(np.argmin(abs(path[:, 0] - x)))
            while a > 0 and flat[a - 1]:
                a -= 1
            while z < len(path) - 1 and flat[z + 1]:
                z += 1
            l = (path[a, 0] + 15) // 30 * 30
            r = round((path[z, 0] - 15) / 30) * 30
            if r <= l:                          # it stood there too shortly to tell: the tile under it
                l = (path[a, 0] + path[z, 0]) / 2 // 30 * 30
                r = l + 30
            if flat[i] and not any(abs(f[2] + half - y) < 6 and f[0] < r and f[1] > l for f in self.floors):
                self.floors.append((l, r, y - half))
        self.stood = []
        good = path[path[:, 0] < path[-1, 0] - 30] if crashed else path
        self.safe = np.vstack([self.safe, good])
        self.safe = self.safe[np.argsort(self.safe[:, 0], kind="stable")]
        if crashed:
            self.bump(path)
            self.deaths.append((path[-1, 0], path[-1, 1]))


def train(true, end, exp, attempts=100, seconds=50, say=print, keep=200):
    """Plays attempts in the simulator until the level is beaten. Returns the attempts needed."""
    lo, hi = index(true, end)
    begin, best, done = time.time(), [], []
    stuck, far = 0, 0.0
    for n in range(1, attempts + 1):
        boxes, sure = exp.fix(exp.boxes), exp.fix(exp.sure)
        if stuck:
            share = (0.1, 0.25, 0.5)[stuck % 3]
            boxes = exp.doubt(boxes, far, share)
            sure = exp.doubt(sure, far, share)
        s, x, path, played, alive = start_state(), 0.0, [], [], True
        start = max(0.0, far - BACK * (1 + stuck // 3 % 5))      # keep what worked, go back further when stuck
        known = best
        if stuck % 3 == 2:                      # the mistake may be far back: plan the whole known part again
            for b in (exp.fix(exp.boxes), exp.fix(exp.sure)):
                b = b[b[:, 1] < far + 330]
                route, reached, ok = plan(b, far + 230, keep=600)
                if ok:
                    known, start = route.tolist(), far - 60
                    break
        while alive and x < end - 340:
            i = len(played)
            if x < start and i < len(known):
                presses = known[i:i + EVERY]
            else:
                presses = decide_seen(boxes, sure, x, s, AHEAD, keep)[:EVERY]
                if not len(presses):                    # it sees no way out: try anyway
                    presses = [n // 2 % 2] * EVERY
            for b in presses:
                played.append(int(b))
                for _ in range(FRAME):
                    x += SPEED / HZ
                    before, speed, flip = s[Y], s[VY], s[FLIP]
                    if step(s, x, int(b), true, lo, hi) <= 0:
                        alive = False
                        path.append((x, before, 9.0 if s[SMALL] else 15.0))
                        break
                    path.append((x, s[Y], 9.0 if s[SMALL] else 15.0))
                    up = -1 if flip else 1
                    if not b and s[MODE] != SHIP and flip == s[FLIP] and up * (s[VY] - speed) > 5 and up * s[VY] > 8:
                        exp.bounce(x, s[Y], up * s[VY], flip)
                if not alive:
                    break
            if time.time() - begin > seconds:
                return None, done
        exp.add(path, not alive)
        done.append(round(x))
        if alive:
            return n, done
        if x > far + 20:
            far, best, stuck = x, played, 0
        else:
            stuck += 1
    return None, done


if __name__ == "__main__":
    lv, d = Level(int(sys.argv[1])), np.load(sys.argv[2])
    t = time.time()
    n, done = train(lv.boxes, lv.end, Experience(d["boxes"], d["sure"]), seconds=float(sys.argv[3]) if len(sys.argv) > 3 else 50)
    print(f"level {lv.number}:", f"beaten on attempt {n}" if n else f"not beaten in {len(done)} attempts, "
          f"best {100 * max(done, default=0) / lv.end:.0f}%", f"({time.time() - t:.0f}s)")
    print("  reached %:", [round(100 * x / lv.end) for x in done])
