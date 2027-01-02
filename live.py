"""The second AI plays the real game. It never opens a level file: it only looks at the screen.

    python live.py --eyes trial_long.npz [--attempts N] [--seconds S] [--keep NAME]

Start a level first, with the game in a 1280x720 window. F8 stops it, and so does
switching to another window. Five programs work side by side:

    main     grabs the screen about 120 times a second and presses the button
    seer     follows the camera, labels pictures and builds the map of the level
    planner  follows the player's movement and plans the next second again and again
    scout    after every attempt, looks for a way past the place of the crash
    dreamer  after every attempt, plans one careful route through all it knows so far
"""
import argparse
import copy
import ctypes
import os
import itertools
import multiprocessing as mp
import sys
import threading
import time
import queue
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")      # enough, and it keeps the processor cool

import cv2
import numpy as np

from learn import MOST, Experience
from look import ROOM, decide_seen, roomy
from levels import PAD, PORTAL, SOLID
from memory import CELL, HIGH, Map
from see import NAMES
from speed import Found
from sim import (BEGIN, BALL, CEIL, CUBE, FLIP, FLOOR, FRAME, GRAVITY, GROUND, HELD, HZ, K, MODE, NS, RATE, SHIP, SMALL, SPEED, SPREAD, UFO, USED, WAS1, WAS2, WAVE, VY, Y, doom, glide, index,
                 chase, plan, retrace, start_state, steer, step, sturdiness, trace)

LENGTH = 40000                  # units of level that fit in the map
WIDE = LENGTH // CELL + 200
FRAMES = int(LENGTH / SPEED * HZ / FRAME) + 400
PX = 2.25
LATE, LATEST = 7, 12            # frames between a decision and its first new button, at least and at most
CALM = 14                       # the same where the level is known already: time to compare more routes
LAG = 3                         # steps the game needs to react to the button
SIGHT = 318                     # units ahead that a picture shows clearly
TURNS = 4                       # times that it looks for a sturdier route after every attempt
KNOWN = 600                     # units ahead that it plans where the level is known already
MANY = 400                      # routes that it compares there
AWAY = 2.0                      # seconds that it goes on by the plan alone when the player is above or below the picture
LOOK = 350                      # units that it looks ahead for a crash while repeating what worked
SLIP = 0.04                     # units that the position is corrected at most, every 22 units
ROW1 = 483 if BEGIN[0] == CUBE else {2: 628}.get(int(BEGIN[0]), 697.5) - BEGIN[3] * PX     # the player's row when an attempt starts
START = -0.5                    # units travelled when a new attempt first shows on the screen

# numbers shared by the three programs
QUIT, ATTEMPT, ZERO, SEQ, TIME, ROW, S_TIME, S_FLOOR, S_ROW, S_SEQ, S_SIGHT, ALIVE, READY, DEATH, FIX, READY2, D_END, D_NEW, WON, LIFTED, D_GOOD = range(21)


class Shared:
    SHAPES = [("n", (32,), np.float64), ("pic", (2, 360, 640, 3), np.uint8), ("press", (FRAMES,), np.int8),
              ("want", (FRAMES, 5), np.float32), ("dream", (FRAMES,), np.int8), ("dwant", (FRAMES, 5), np.float32), ("sum", (HIGH, WIDE, len(NAMES)), np.float32), ("seen", (HIGH, WIDE), np.float32),
              ("did", (FRAMES * FRAME,), np.int8), ("speeds", (64, 3), np.float64)]

    def __init__(self, name=None):
        size = sum(int(np.prod(s)) * np.dtype(t).itemsize + 64 for _, s, t in self.SHAPES)
        self.mem = shared_memory.SharedMemory(name=name, create=name is None, size=size)
        at = 0
        for key, shape, kind in self.SHAPES:
            setattr(self, key, np.ndarray(shape, kind, self.mem.buf, at))
            at += int(np.prod(shape)) * np.dtype(kind).itemsize
            at += -at % 64
        self.name = self.mem.name

    def map(self):
        out = Map(0, (self.sum, self.seen))
        out.clock = Found(self.speeds)
        return out


# ---------------------------------------------------------------- seer
def planned(want, x):
    """The height that the player should have at x, or nan if there is no plan for there.

    Also nan if it is not on foot: the camera does not follow the player then.
    """
    i = (x / SPEED * HZ + 1 - SPREAD) / FRAME - 1       # row i belongs to the end of frame i
    if not 0 <= i < FRAMES - 1:
        return np.nan
    a, b = want[int(i)], want[int(i) + 1]
    if not (a[4] and b[4]) or a[2] != CUBE or b[2] != CUBE:
        return np.nan
    return float(a[0] + (b[0] - a[0]) * (i - int(i)))


def falls_up(want, x):
    """Whether the player should be falling upwards at x: the camera follows it differently then."""
    i = int((x / SPEED * HZ + 1 - SPREAD) / FRAME - 1)
    return 0 <= i < FRAMES and bool(want[i, 4] and want[i, 3])


def apart(want, i, y, frames=3):
    """How far height y is from the path around frame i.

    The same jump a moment earlier or later is still the same path, so it looks a few frames both ways.
    """
    part = want[max(i - frames, 0):i + frames + 1]
    part = part[part[:, 4] > 0, 0]
    return max(part.min() - y, y - part.max(), 0.0) if len(part) else 0.0


def seer(name, eyes):
    """Follows the camera's height and builds the map."""
    from camera import Camera
    from see import load
    cv2.setNumThreads(1)
    sh, net = Shared(name), load(eyes)
    n, level = sh.n, sh.map()
    attempt, last, turn = -1, 0, 0
    n[READY] = 1
    while not n[QUIT]:
        if n[SEQ] == last or not n[ALIVE]:
            time.sleep(0.001)
            if n[ATTEMPT] == attempt:
                continue
        if n[ATTEMPT] != attempt:
            attempt, cam, added, arrows, sides, off = n[ATTEMPT], Camera(), -99, 0j, 0.0, 0
        if n[SEQ] == last:
            continue
        seq = last = n[SEQ]
        t, row, pic = n[TIME], n[ROW], sh.pic[int(seq) % 2].copy()
        if n[SEQ] > seq + 1 or n[ATTEMPT] != attempt:       # it was overwritten while copying
            continue
        x = (t - n[ZERO]) * SPEED               # counts time; place is where that is in the level
        if x < 0:
            continue
        place = float(level.clock.to_x(x))
        cam.flip = falls_up(sh.want, x)
        if not pic.any():                       # the picture turns around: the camera moves on meanwhile
            n[S_FLOOR] = cam.coast(x, row, planned(sh.want, x))
            continue
        high = planned(sh.want, x)
        if np.isnan(row) and not np.isnan(high):    # faster than the camera: where the plan says, if that is out of sight
            at = cam.ahead(x) - high * PX
            row = at if not 10 < at < 710 else row
        floor = cam.see(pic, place, row, high, x)
        n[S_TIME], n[S_FLOOR], n[S_ROW], n[S_SEQ] = t, floor, row, seq
        # physics knows the height better than the picture while the player stands somewhere
        if n[FIX]:
            cam.nudge(max(min(n[FIX], 4.0), -4.0))
            n[FIX] = 0
        if x - added >= 22:
            was = off
            z, many, off = level.add(net, pic, place, floor, turn, None if np.isnan(row) else (floor - row) / PX)
            if level.speedy or not level.clock.same:
                level.clock.update(level.near(place - 60, place + SIGHT + 60), place)
            if off and abs(off - was) <= CELL:      # twice in a row: the camera was followed wrongly
                cam.nudge(off * PX)
                n[LIFTED], off = x, 0
            # the game's clock is a little faster than this one, which adds up to half a block in a
            # level. Blocks stand on a grid, so their sides show how far off the position is.
            arrows, sides = 0.97 * arrows + z, 0.97 * sides + many
            if sides > 60 and abs(arrows) > 0.8 * sides:
                move = min(max(0.1 * np.angle(arrows) * 30 / (2 * np.pi), -SLIP), SLIP)
                arrows *= np.exp(-2j * np.pi * move / 30)
                if n[ATTEMPT] == attempt and n[ALIVE]:
                    n[ZERO] += move / float(level.clock.speed(x))
            turn += 1
            added = x
            n[S_SIGHT] = level.clock.to_u(place + SIGHT)


# ---------------------------------------------------------------- planner
class Body:
    """What the player is doing: the physics of the simulator, corrected by what is seen."""

    def __init__(self, did=None, want=None):
        self.did, self.want = did, want # the button as it really was, for every step, and the path a ship follows
        self.known = 0                  # step until which that button is known
        self.s, self.k = start_state(), 0
        self.seen, self.odd, self.path = [], 0, []
        self.guess = []                 # step, height by physics alone, height seen
        self.states = []                # x, height, vertical speed, mode, upside down, small
        self.whole = []                 # x and everything the simulator knows about the player there
        self.last = []                  # the last pads, rings and portals that it used, newest first
        self.gate = None                # the last portal
        self.asked = 0                  # step when it last checked if it moves the way it thinks
        self.since = 0                  # step since when it moves this way
        self.entered = 0.0              # x where the way of moving changed last
        self.rows = []                  # step, the floor's row on the screen
        self.rest = None                # where that row is while the camera rests, and x where this part began

    def flown(self, end, before):
        """The path it really took, as something to follow next time. before = the path it followed."""
        q = np.array([v for v in self.states if v[0] <= end])
        out = np.zeros((FRAMES, 5), np.float32)
        x = ((np.arange(FRAMES) + 1) * FRAME + SPREAD - 1) * SPEED / HZ
        i = np.clip(np.searchsorted(q[:, 0], x), 0, len(q) - 1)
        out[:] = np.column_stack([np.interp(x, q[:, 0], q[:, 1]), np.interp(x, q[:, 0], q[:, 2]), q[i, 3], q[i, 4], (x <= end) * (1 + q[i, 5])])
        out[x > end] = 0
        early = x < q[0, 0] - 3                 # it was not watching yet
        out[early] = before[early]
        return out

    @property
    def x(self):
        return self.k * SPEED / HZ

    def forward(self, k, press, boxes, lo, hi, s=None):
        s, i, x = self.s if s is None else s, self.k, 0.0
        self.through = False            # did it have to pass through something deadly?
        for i in range(self.k, k):
            x = (i + 1) * SPEED / HZ
            keep, frame = s.copy(), max(i - SPREAD, 0) // FRAME
            button = int(press[frame])
            if s[MODE] == SHIP and self.did is not None:    # it is steered, not flown by the planned buttons
                if i < self.known:
                    button = int(self.did[i])
                elif self.want[frame, 4]:
                    button = int(steer(s[Y], s[VY], *self.want[frame, [0, 1, 3]].tolist()))
            if step(s, x, button, boxes, lo, hi) <= 0:
                s[:], self.through = keep, True     # the map says this is deadly, but it is still alive
                s[Y] += s[VY] * K
        return s

    def thrown(self, up):
        """Where a jump pad threw it up: the place from which the arc fits what was seen.

        Returns x, height, speed of the throw and if it fell onto the pad, or None if no throw
        explains it. Pads lie on blocks, so a throw from a block's height is more likely.
        """
        if self.s[MODE] in (SHIP, UFO, WAVE):
            return None
        ks, by, ys = np.array(self.guess).T
        half, less = (9, 0.8) if self.s[SMALL] else (15, 1.0)
        best = (6.0, None)                      # the arc may be this far off on average
        for k in range(int(ks[-1]) - 45, int(ks[-1]) - 6):
            if k < ks[0]:
                continue
            y0, m = np.interp(k, ks, by), np.maximum(ks - k, 0)
            falls = up * (np.interp(k - 4, ks, by) - y0) > 3
            foot = up * y0 - (half + 4 if falls else half)
            grid = min(abs(foot - 30 * round(foot / 30)), 10)
            for v in (16.0, 10.4):
                arc = y0 + up * (v * less * K * m - GRAVITY * K * K * m * (m + 1) / 2)
                off = np.where(m > 0, arc, by) - ys
                off = float(np.sqrt((off[ks > ks[-1] - 60] ** 2).mean())) + 0.2 * grid
                if off < best[0]:
                    best = (off, (k * SPEED / HZ, y0, v, falls))
        return best[1]

    def renumber(self, boxes):
        """The map is cut out anew for every picture, so what the player used last has another number now."""
        self.s[[USED, WAS1, WAS2]] = -1
        for c, b in zip((USED, WAS1, WAS2), self.last):
            i = np.nonzero((boxes[:, 0] == b[0]) & (abs(boxes[:, 1:3] - b[1:3]) < 10).all(1))[0]
            self.s[c] = i[0] if len(i) else -1

    def stands(self, ys, up, boxes):
        """1 if it stands somewhere. At the top of a jump the height hardly changes for a moment either."""
        if np.ptp(ys) >= 2.5:
            return 0
        x, foot = self.x, ys.mean() - (9 if self.s[SMALL] else 15) * up
        b = boxes[(boxes[:, 0] == SOLID) & (boxes[:, 1] < x + 15) & (boxes[:, 3] > x - 15)]
        if (abs(b[:, 4 if up > 0 else 2] - foot) < 6).any() or up > 0 and abs(foot - self.s[FLOOR]) < 6:
            return 1
        long = [v[1] for v in self.seen if v[0] > self.k - 40]          # nothing on the map, but it stays there
        return int(self.k - self.seen[0][0] >= 24 and len(long) >= 4 and np.ptp(long) < 3)

    def mistaken(self, press, boxes, lo, hi, exp):
        """Finds out from its flight that it went through a portal without noticing."""
        s, k = self.s, self.k
        ks, _, ys = np.array([v for v in self.guess if v[0] > max(k - 75, self.since)] or [(0, 0, 0)], float).T
        if len(ks) < 5 or ks[-1] - ks[0] < 45 or np.ptp(ys) < 20:
            return False
        self.asked = k
        ship, best = s[MODE] == SHIP, (1.8, None)
        if self.did is not None:                # what the button really did
            keys = np.array(self.did[int(ks[0]):k], np.int64)
        else:
            keys = np.array([press[max(q - SPREAD, 0) // FRAME] for q in range(int(ks[0]), k)], np.int64)
        now = retrace(ks, ys, s[MODE], s[FLIP], keys, boxes, lo, hi, s[SMALL], s[RATE])[0]
        if ship:
            now = min(now, chase(ks, ys, s[FLIP], s[SMALL]))
        if now < 4:
            return False
        for mode, flip, small in itertools.product((CUBE, SHIP, BALL, UFO, WAVE), (0.0, 1.0), (0.0, 1.0)):
            if (mode, flip, small) == (s[MODE], s[FLIP], s[SMALL]) or ship and mode == SHIP and flip == s[FLIP]:
                continue
            off, end = retrace(ks, ys, mode, flip, keys, boxes, lo, hi, small, s[RATE])
            off += 0.3 * (flip != s[FLIP]) + 0.5 * (mode in (BALL, UFO, WAVE)) + 0.5 * (small != s[SMALL])     # the usual things first
            if off < best[0] and (end[MODE], end[FLIP], end[SMALL]) == (mode, flip, small):
                best = off, end
        if best[1] is None or now < 3 * best[0]:
            return False
        end, x, y = best[1], ks[0] * SPEED / HZ, ys[0]
        if end[FLIP] != s[FLIP]:
            exp.changed(x, y, 11 if end[FLIP] else 10, self.gate)
        if end[SMALL] != s[SMALL]:
            exp.changed(x, y, 21 if end[SMALL] else 20, self.gate)
        if end[MODE] != s[MODE]:
            exp.changed(x, y, int(end[MODE]), self.gate)
            self.entered = x
            if end[MODE] != CUBE:
                tall = 240.0 if end[MODE] == BALL else 300.0
                end[FLOOR] = max(0.0, np.floor((y - tall / 2) / 30) * 30)
                end[CEIL] = end[FLOOR] + tall
        else:
            end[FLOOR], end[CEIL] = s[FLOOR], s[CEIL]
        end[[USED, WAS1, WAS2]] = s[[USED, WAS1, WAS2]]
        s[:] = end
        self.odd, self.since = 0, k - 75
        return True

    def room(self, floor, exp):
        """In ship and ball parts the camera comes to rest in the middle between floor and ceiling.

        So where it rests tells how high they are. The portal alone is not enough: its height is
        rounded to whole blocks, and one that looks a bit too low can move the ceiling by a block.
        It stays there until the next portal. Returns how far off the row on the screen is by now.
        """
        s, flies = self.s, self.s[MODE] != BALL
        self.rows = [q for q in self.rows if q[0] > self.k - 45] + [(self.k, floor)]
        rows = [q[1] for q in self.rows]
        if s[MODE] != CUBE and self.rest and self.rest[1] == self.entered and abs(self.rest[0] - floor) < 14:
            return self.rest[0] - floor
        if s[MODE] == CUBE or self.k - self.rows[0][0] < 30 or max(rows) - min(rows) > 3:
            return 0.0
        base = (floor - (697.5 if flies else 629)) / PX
        near = round(base / 30) * 30.0
        if near < 0 or abs(base - near) > 5 or (self.k * SPEED / HZ - self.entered) < 75:
            return 0.0
        self.rest = near * PX + (697.5 if flies else 629), self.entered
        if near != s[FLOOR]:
            tall = 300.0 if flies else 240.0
            for x, q in [*self.whole, (self.x, s)]:
                if x >= self.entered and q[MODE] == s[MODE]:
                    q[FLOOR], q[CEIL] = near, near + tall
        if self.entered:
            exp.measured(self.entered, int(s[MODE]), near)
        return self.rest[0] - floor

    def watch(self, k, y, press, boxes, lo, hi, exp):
        """Moves on to step k, where the player was seen at height y."""
        self.renumber(boxes)
        s = self.s
        was = s[USED]
        way = s[MODE], s[FLIP], s[SMALL]
        self.forward(k, press, boxes, lo, hi)
        self.k = k
        if way != (s[MODE], s[FLIP], s[SMALL]):
            self.since = k
        if way[0] != s[MODE]:
            self.entered = self.x
        if s[USED] != was:
            new = [boxes[int(s[c])].copy() for c in (USED, WAS1, WAS2) if s[c] >= 0]
            self.last = (new + [b for b in self.last if not any((b == q).all() for q in new)])[:3]
        if self.last and self.last[0][0] == PORTAL:
            self.gate = self.last[0]
        half = 9.0 if s[SMALL] else 15.0
        self.path.append((self.x, y, half))
        self.seen = (self.seen + [(k, y)])[-14:]
        miss = y - s[Y]
        self.guess = (self.guess + [(k, s[Y], y)])[-30:]
        if (s[MODE] == SHIP or self.odd > 1) and k - self.asked > 8 and self.mistaken(press, boxes, lo, hi, exp):
            return miss
        if s[MODE] == SHIP:
            if s[GROUND] and abs(miss) < 4:     # it lies on something, so its height is certain
                return miss
            s[Y] += 0.5 * miss
            s[VY] += 0.12 * miss
            return miss
        if s[MODE] == WAVE and abs(miss) < 30:  # its speed is always known, so only the height can be off
            s[Y] += 0.4 * miss
            self.odd = 0 if abs(miss) < 7 else self.odd + 1
            return miss
        if abs(miss) < 7:
            self.odd = 0
            if not s[GROUND]:
                s[Y] += 0.3 * miss
            return miss
        self.odd += 1
        if self.odd >= 3 and len(self.seen) >= 4:       # something it did not know about happened
            ks, ys = np.array(self.seen[-4:]).T
            up = -1 if s[FLIP] else 1
            # gravity bends the path, so take that out before looking at its slope
            ago = ks[-1] - ks
            bend = up * {CUBE: 1.0, BALL: 0.6, UFO: 0.5, WAVE: 0.0}[int(s[MODE])] * GRAVITY * K * K * ago * (ago - 1) / 2
            speed = np.polyfit(-ago, ys + bend, 1)[0] / K
            pressed = any(press[max(q - SPREAD, 0) // FRAME] for q in range(k - 40, k))
            if speed * up > 5 and not pressed and s[VY] * up < 5:
                at = self.thrown(up)
                if at:
                    exp.bounce(*at[:3], s[FLIP], at[3], boxes, half)
            fell, s[Y], s[VY] = s[VY] * up < -4, y, speed
            s[GROUND] = self.stands(ys, up, boxes)
            if fell and up > 0 and np.ptp(ys) < 2.5 and ys.mean() > 20:     # it should be falling, but something holds it
                # blocks often look a little shorter than they are, so one that ends just behind it can still hold it
                b = boxes[(boxes[:, 0] == SOLID) & (boxes[:, 1] < self.x + 25) & (boxes[:, 3] > self.x - 25)]
                if not (abs(b[:, 4] - ys.mean() + half) < 6).any():
                    exp.stood.append((self.x, float(ys.mean()), half))
                s[GROUND] = 1
            if s[GROUND]:
                s[VY] = 0
            self.odd = 0
        return miss


def risk(boxes, end, presses):
    """Crashes per unit when a route is played with small timing errors, and where they happen."""
    share, fails = sturdiness(boxes, end, presses, tries=300)
    return len(fails) / max(share * 300 * end + sum(fails), 1.0), fails


def careful(boxes, sure, end):
    """Plans the level up to end with as much room around the ship as there is.

    Gives sturdier and sturdier routes: after every one it tries out where small timing errors are
    deadly, and there it is more careful the next time. Every route is its buttons, the path that goes
    with them, how far they get and its risk. The path has to come from the same map as the buttons:
    with less room the same buttons lead somewhere else.
    """
    for room in (*ROOM, 0):
        used = roomy(boxes, room) if room else boxes
        presses, x, ok = plan(used, end, keep=600)
        if ok:
            break
    if not ok:                              # maybe something it saw is not really there
        other, x2, _ = plan(sure, end, keep=600)
        if x2 > x:
            used, presses, x, boxes = sure, other, x2, sure
    wary, least = np.ones(int(end // 30) + 20), np.inf
    for turn in range(TURNS):
        way = trace(used, x + 60, presses)
        if len(way) < 60:
            return
        chance, fails = risk(boxes, x, presses)
        if chance < least:
            least = chance
            yield presses, way, min(x, way[-1, 0]), chance
        spots, counts = np.unique(np.round(np.array(fails) / 50) * 50, return_counts=True)
        weak = spots[np.argsort(-counts)][:4][np.sort(counts)[::-1][:4] >= 6]
        if not len(weak) or turn == TURNS - 1:
            return
        for at in weak:                     # the mistake is made some way before the crash
            wary[max(int((at - 200) // 30), 0):int((at + 30) // 30) + 1] *= 4
        presses, new, _ = plan(used, end, keep=600, wary=wary)
        if new < x - 1:
            return


HARD = 900          # how far before the furthest crash it may pass things more closely, when it finds no other way


def turn_back(whole, best, boxes, far, more, most=2000):
    """How far before a crash it has to start doing something else.

    Tries places further and further back on the way it came, until there is a way past the crash.
    more = how many places further back than that; most = how far back to look. Returns the first
    frame that changes, the new buttons and the path that belongs to them, or None if there is no way.
    """
    xs = np.array([v[0] for v in whole])
    for back in range(300, most, 150):
        i = int(np.searchsorted(xs, far - back + 70))       # the first new button comes a little later
        if i >= len(xs) or far - back < 0:
            return None
        k, s = int(round(xs[i] * HZ / SPEED)), whole[i][1].copy()
        first = -(-k // FRAME)
        on = np.nonzero((boxes[:, 0] == PAD) & (abs((boxes[:, 1] + boxes[:, 3]) / 2 - xs[i]) < 28) & (boxes[:, 2] <= s[Y] + 15)
                        & (boxes[:, 4] >= s[Y] - 15))[0]
        s[[USED, WAS1, WAS2]] = -1                          # this map has other numbers than the one it had then
        s[[USED, WAS1, WAS2][:len(on)]] = on[:3]
        lo, hi = index(boxes, far + 400, max(xs[i] - 200, 0))
        for j in range(k, first * FRAME):                   # plans begin at a whole frame
            step(s, (j + 1) * SPEED / HZ, int(best[max(j - SPREAD, 0) // FRAME]), boxes, lo, hi)
        x, old = first * FRAME * SPEED / HZ, (int(best[first - 1]), int(best[first - 2]))
        for end in (far + 230, far + 100):
            presses, _, ok = plan(boxes, end, s, x, keep=300, old=old)
            if ok:
                break
        if ok and more:
            more -= 1
        elif ok:
            return first, presses, path_of(s, first, presses, old[0], boxes, lo, hi)
    return None


def path_of(s, first, presses, before, boxes, lo, hi):
    """Height, speed, mode and upside down after every frame of a plan, for steering the ship."""
    q, out = s.copy(), np.zeros((len(presses), 5), np.float32)
    for i, p in enumerate(presses):
        b = presses[i - 1] if i else before
        for j in range(FRAME):
            keep = q.copy()
            if step(q, ((first + i) * FRAME + j + 1) * SPEED / HZ, int(p if j >= SPREAD else b), boxes, lo, hi) <= 0:
                q[:] = keep
        out[i] = q[Y], q[VY], q[MODE], q[FLIP], 1 + q[SMALL]
    return out


def joins(way, presses, trail, lead, first):
    """After how many frames of a new plan the player is back on the old path, or 0.

    way = the path of the new plan; trail, lead = path and buttons of the old one; first = the
    frame where the new plan begins.
    """
    n = min(len(way), len(trail) - first)
    a, b = way[:n], trail[first:first + n]
    same = presses[:n] == lead[first:first + n]
    same[2:] &= same[1:-1] & same[:-2]          # a button remembers what was before
    same[:2] = False
    same &= (b[:, 4] == a[:, 4]) & (a[:, 2] == b[:, 2]) & (a[:, 3] == b[:, 3]) & (a[:, 2] != SHIP)
    same &= (abs(a[:, 0] - b[:, 0]) < 2) & (abs(a[:, 1] - b[:, 1]) < 0.4)
    return int(np.argmax(same)) + 1 if same.any() else 0


def newest(jobs):
    """The last thing that was put into a queue, or None if nothing comes for a moment."""
    try:
        job = jobs.get(timeout=0.2)
        while not jobs.empty():             # only the newest map matters
            job = jobs.get()
        return job
    except queue.Empty:
        return None


def scout(name, crashes, found, jobs):
    """Finds out how to get past the last crash. That takes longer than the pause between attempts."""
    sh = Shared(name)
    while not sh.n[QUIT]:
        job = newest(crashes)
        if job is None:
            continue
        exp, whole, best, far, stuck = job
        known = sh.map().part(0, far + 330)
        raw, back = (known.boxes(), known.boxes(True)), None
        exp.hard = far - HARD
        for exp.most in MOST:               # as careful as possible, but there must be a way
            known = exp.fix(raw[0]), exp.fix(raw[1])
            back = turn_back(whole, best, known[0], far, stuck % 6, 2000 if exp.most == MOST[-1] else 800)
            if back or not whole or sh.n[QUIT]:
                break
        found.put((far, exp.most, back))
        jobs.put((*known, far + 230, best[:int(max(far - 30, 0) / SPEED * HZ / FRAME)]))


def dreamer(name, jobs):
    """Plans the known part of the level from start to end, more carefully than there is time for while playing."""
    ctypes.windll.kernel32.SetPriorityClass(-1, 0x4000)     # playing comes first
    sh = Shared(name)
    n = sh.n
    while not n[QUIT]:
        job = newest(jobs)
        if job is None:
            continue
        boxes, sure, end, best = job
        worked = None
        for presses, way, x, chance in careful(boxes, sure, end):
            if worked is None:                      # is it sturdier than what worked best so far?
                worked = risk(boxes, len(best) * FRAME * SPEED / HZ, best)[0] if len(best) > 60 else np.inf
            rows = np.minimum(np.arange(1, len(presses) + 1) * FRAME + SPREAD - 1, len(way) - 1)
            n[D_NEW] += 1                           # odd: being written
            sh.dream[:] = 0
            sh.dream[:len(presses)] = presses
            sh.dwant[:] = 0
            sh.dwant[:len(presses)] = np.column_stack([way[rows][:, [1, 3, 4, 6]], 1 + way[rows][:, 7]])
            n[D_END], n[D_GOOD] = x, chance < 0.7 * worked
            n[D_NEW] += 1
            if n[QUIT] or not jobs.empty():
                break


def warm(sh):
    """The first call of a compiled function can take seconds, so call them all before the game starts."""
    box = np.array([[0, 90.0, 0, 120, 30, 0, 15]])
    decide_seen(box, box, 0.0, start_state(), 320, 50)
    ship = start_state()
    ship[MODE], ship[Y], ship[CEIL], ship[GROUND] = SHIP, 150, 300, 0
    decide_seen(box, box, 0.0, ship, 320, 50)
    path_of(ship, 0, np.zeros(4, np.int8), 0, box, *index(box, 900.0))
    steer(0.0, 0.0, 0.0, 0.0, 0.0)
    doom(start_state(), 0, 4, sh.press, sh.want, np.zeros((1, 7)), *index(np.zeros((1, 7)), 90.0))
    for mode in (CUBE, SHIP):           # a flight that fits nothing, so it tries everything
        body = Body(sh.did, sh.want)
        body.s[MODE], body.k = mode, 90
        body.guess = [(k, 15.0, 15.0 + k * k / 40) for k in range(0, 91, 6)]
        body.mistaken(sh.press, box, *index(box, 900.0), Experience(np.zeros((0, 7)), np.zeros((0, 7))))


def planner(name, seed, log, memory, crashes, found):
    sh = Shared(name)
    n, level = sh.n, sh.map()
    exp = Experience(np.zeros((0, 7)), np.zeros((0, 7)))
    tries, far, stuck, redo, best, out = -1, 0.0, 0, 0.0, sh.press.copy(), open(log, "w")
    flown = sh.want.copy()              # the path that belongs to the best buttons
    warm(sh)
    paths, whole = [], []
    if memory and Path(memory).exists():                # go on where the last session stopped
        old = np.load(memory)
        wide = old["sum"].shape[1]
        kinds, safe = old["sum"].shape[2], old["safe"]          # files from before it knew all kinds and sizes have fewer columns
        rows = len(old["sum"])
        level.sum[:rows, :wide, :kinds], level.seen[:rows, :wide] = old["sum"], old["seen"]
        level.sum[:rows, :wide, kinds:] = np.log(0.02) * old["seen"][..., None]
        exp.deaths, exp.pads = [tuple(d) for d in old["deaths"]], old["pads"].tolist()
        exp.blocks = old["blocks"].tolist() if "blocks" in old else []
        if "speeds" in old:
            sh.speeds[:] = old["speeds"]
        exp.safe = safe if safe.shape[1] == 3 else np.column_stack([safe, np.full(len(safe), 15.0)])
        exp.maybe = [tuple(q) for q in old["maybe"]] if "maybe" in old else []
        exp.floors = [tuple(q) for q in old["floors"]] if "floors" in old else []
        exp.portals = old["portals"].tolist() if "portals" in old else []
        exp.halls = old["halls"].tolist() if "halls" in old else []
        far, best = float(old["far"]), old["press"].copy()
        flown = old["want"].copy() if "want" in old else flown
        sh.press[:], sh.want[:] = best, flown
        whole = [(v[0], np.r_[v[1:], np.zeros(NS + 1 - len(v))]) for v in old["whole"]] if "whole" in old else []
        for v in whole:
            v[1][RATE] = v[1][RATE] or 1.0              # from before it knew other speeds
    n[READY2] = 1
    body, ways, route, used, weak, back = None, None, 0.0, 0, False, None
    before, many = exp, MANY
    duds, fails = 0, 0                  # early crashes on calculated routes, and on the route that worked, since the last progress
    again, anew = [], None              # crashes long before the furthest place, and from where to plan anew because of them
    if far:
        crashes.put((copy.deepcopy(exp), whole, best.copy(), far, 0))
    made = []                           # what it decided, to find out later why something went wrong
    walls = []                          # and the maps on which it found no way
    trap, early = None, 0.0             # where it last lost its way out, and how far before the crash to change something
    while not n[QUIT]:
        if n[ATTEMPT] != tries or not n[ALIVE]:
            if body is not None and body.path:          # the attempt is over: learn from it
                x, path = n[DEATH], np.array(body.path)
                path = path[path[:, 0] <= x]
                last_y = path[-1, 1] if len(path) else 0.0
                paths.append(path)
                if len(path) > 8:
                    before, last_x = copy.deepcopy(exp), path[-1, 0]
                    exp.unbelieve(x)
                    for at in lifted:           # the height was wrong until there
                        path = path[(path[:, 0] < at - 300) | (path[:, 0] > at + 30)]
                    if len(path):               # without its end, where it crashed is not certain
                        sure, at = path[-1, 0] == last_x, int(x / SPEED * HZ)
                        if sure and 0 < at - body.k < 40:       # it went on for a moment after the last picture
                            if body.s[MODE] == SHIP:            # it is steered, not flown by the planned buttons
                                last_y = body.s[Y] + body.s[VY] * K * (at - body.k)
                            else:
                                last_y = body.forward(at, sh.press, boxes, lo, hi, body.s.copy())[Y]
                            path = np.vstack([path, (x, last_y, path[-1, 2])])
                        exp.add(path, sure)     # only real sightings: a line between them could cut a corner
                    exp.tame(level.part(0, max(x, far) + 330).boxes())
                    weak = x < far - 300        # what worked once passes something too closely: plan it again
                    if weak and ways is not None:       # the calculated route was no good: that says nothing about the one that worked
                        duds += 1
                    elif weak:
                        fails += 1
                    if weak and ways is None:   # twice at the same place: do not repeat it there, and begin earlier every time
                        again.append(x)
                        same_place = [v for v in again if abs(v - x) < 100]
                        if len(same_place) > 1:
                            anew = max(min(same_place) - 200 - 150 * (len(same_place) - 1), 0.0)
                            for p in exp.rethink(level.part(0, x + 530).boxes(), x):
                                print(f"no longer believes in the {'portal' if p[0] == PORTAL else 'pad'} at {p[1]:.0f}", file=out, flush=True)
                    if x > far + 20:
                        again, anew, duds, fails = [], None, 0, 0
                    if x > far + 20:
                        far, stuck, redo, best, flown, whole, back = x, 0, 0.0, sh.press.copy(), body.flown(x - 20, sh.want), body.whole, None
                    else:
                        whole = body.whole if not whole and x > far - 60 else whole
                        stuck += 1
                        redo = max(redo, far - x + 300) if x < start else redo
                    # by the time it saw the danger it was too late: the jump before that has to change
                    early = min(far - trap + 150, 900.0) if trap and x > far - 60 else 0.0
                    print(f"died at {x:.0f}, height {last_y:.0f}; furthest {far:.0f}, tries there {stuck}{', on a calculated route' if ways is not None else ''}; "
                          f"route to {route:.0f}, planning from {start:.0f}, left the route at {left}, rejoined {rejoined} times, warned {saved} times, height put right at {[round(v) for v in lifted]}; "
                          f"no way out since {trap and round(trap)}, typical miss {np.median(misses):.1f}, plans {plans}, late {late} of which {saves} used, {np.mean(ms or [0]):.0f} ms, caution {exp.most}"
                          + ("; late ones: picture {:.0f} ms old, map {:.0f} ms, plan {:.0f} ms".format(*np.median(slow, 0)[1:]) if slow else ""), file=out, flush=True)
                sh.press[:], sh.want[:] = best, flown
                body, used, ways = None, -1, None
                crashes.put((copy.deepcopy(exp), whole, best, far, stuck))
            while not found.empty():                    # the scout has looked for a way past the crash
                new_far, most, way = found.get()
                if new_far == far:
                    exp.most, exp.hard, back = most, far - HARD, way
            # repeating what worked is the most reliable; when that stays stuck, try a whole new route
            if (weak or stuck % 3 == 2 or n[D_GOOD]) and duds <= fails and n[D_NEW] != used and n[D_NEW] % 2 == 0 and n[D_NEW] > 0 and n[ATTEMPT] == tries \
                    and n[D_END] > far - 50:
                used, route = n[D_NEW], n[D_END]        # a new careful route is ready
                sh.press[:], ways = sh.dream, sh.dwant.copy()
            if n[ATTEMPT] == tries or not n[ALIVE]:
                time.sleep(0.002)
                continue
            tries, body, last = n[ATTEMPT], Body(sh.did, sh.want), 0
            exp.begin()
            misses, ms, plans, late, saves, slow, hurry = [], [], 0, 0, 0, [], False
            lifted, n[LIFTED] = [], 0
            needs, calm = [], []                        # frames that the last quick plans took, and the others
            start, trap = max(0.0, far - max(300 * (1 + stuck // 2 % 6), redo, early)), None
            lost, left, same, rejoined, bad, saved = 0, None, 0, 0, 0, 0
            lead, trail = sh.press.copy(), flown        # the buttons to repeat, and their path
            if back and ways is None and stuck % 3 < 2 and (not redo or stuck % 2 == 0):    # it knows a way past the crash
                first, new, way = back
                trail = flown.copy()
                for to, part in ((lead, new), (trail, way), (sh.press, new), (sh.want, way)):
                    to[first:first + len(new)] = part
                route, start = (first + len(new)) * FRAME * SPEED / HZ, 0.0
                start = max(route - 250, first * FRAME * SPEED / HZ)
            if ways is not None:                        # follow the careful route, then plan while playing
                sh.want[:] = trail = ways
                start = max(0.0, min(route, far + 60) - 300 * (1 + stuck // 2 % 4))
            if anew is not None:
                start = min(start, anew)
            begin = start
            rng = np.random.default_rng([seed, int(tries)])
            forget = {}
        if n[S_SEQ] == last:
            time.sleep(0.0005)
            continue
        last, t, floor, row = n[S_SEQ], n[S_TIME], n[S_FLOOR], n[S_ROW]
        if n[LIFTED]:
            lifted, n[LIFTED] = lifted + [n[LIFTED]], 0
        begun = time.perf_counter()
        k = int((t - n[ZERO]) * HZ)
        if k <= body.k or np.isnan(row):
            continue
        x = k * SPEED / HZ
        quick = min(max(int(np.ceil(np.quantile(needs, 0.8))) + 2, LATE), LATEST) if needs else LATE
        sight, keep, wide, wait = n[S_SIGHT], 160, 460, quick
        if x + SIGHT < far:                 # it has been here before: look further ahead, from memory
            sight, keep, wide = max(sight, min(far + 200, x + KNOWN + 40)), int(many), KNOWN + 260
            wait = min(max(int(np.ceil(np.quantile(calm, 0.8))) + 2, LATE), CALM + 2) if calm else CALM
        window = level.part(max(min(x, body.x) - 120, 0), x + wide)      # from where it was seen last

        def known_boxes(sure=False):
            b = exp.fix(window.boxes(sure))
            if stuck and route < far + 50:  # maybe something near the stuck place is not really there
                share = (0.1, 0.25, 0.5)[stuck % 3]
                near = (b[:, 0] <= 1) & (b[:, 3] > far - 150) & (b[:, 1] < far + 350)
                for i in np.nonzero(near)[0]:
                    key = (int(b[i, 0]), round(b[i, 1] / 20), round(b[i, 2] / 20))
                    near[i] = forget.setdefault(key, rng.random() < share)
                b = b[~near]
            return b

        boxes = known_boxes()
        lo, hi = index(boxes, x + wide, min(x, body.x))
        y = (floor - row) / PX
        s = body.s
        if s[MODE] != CUBE and s[FLOOR] == 0 and body.k == 0 and BEGIN[0] == CUBE:
            s[MODE] = CUBE
        body.known = int((time.perf_counter() - n[ZERO]) * HZ) + LAG
        miss = body.watch(k, y, sh.press, boxes, lo, hi, exp)
        off = body.room(floor, exp)
        if off:
            n[FIX] = 0.3 * off
        misses.append(abs(miss))
        # if the physics got it wrong here, the route to repeat should hold what was seen
        body.states.append((x, s[Y] if abs(s[Y] - y) < 8 else y, s[VY], s[MODE], s[FLIP], s[SMALL]))
        body.whole.append((x, s.copy()))
        if s[MODE] != SHIP and s[GROUND] and 1 < abs(miss) < 14:
            n[FIX] = -0.3 * miss * PX
        now = min(max((k - SPREAD) // FRAME, 0), FRAMES - 1)
        w = sh.want[now]
        if x < start and (w[4] or s[MODE] != SHIP):     # repeat what worked; a ship needs a path to follow
            lost = lost + 1 if w[4] and apart(sh.want, now, y) > (30 if w[2] == SHIP else 14) else 0
            if lost >= 4:                               # off that path: improvise from here
                start, left = 0.0, (round(x), round(y), round(float(w[0])))
                same = 0
                continue
            # it never comes back to exactly the same place, so look if the same buttons still work
            crash = doom(s, k, int(LOOK / SPEED * HZ), sh.press, sh.want, boxes, lo, hi) if x + SIGHT < far else 0.0
            bad = bad + 1 if crash and abs(miss) < 5 else 0
            if bad < 3:
                continue
            if crash - x < 130:                         # hurry
                keep, wait = 160, quick
        else:
            crash = 0.0
        # back on the path that worked, standing in the same place: go on repeating
        f = trail[min(max((k - SPREAD) // FRAME, 0), FRAMES - 1)]
        if left and f[4] and x < begin - 100 and f[2] == s[MODE] == SHIP:
            if abs(f[0] - y) < 8 and abs(f[1] - s[VY]) < 1.5 and f[3] == s[FLIP]:
                i = k // FRAME + 3
                sh.press[i:], sh.want[i:] = lead[i:], trail[i:]
                start, lost, left = begin, 0, None
                rejoined += 1
                continue
        elif left and f[4] and x < begin - 100 and f[2] == s[MODE] and s[GROUND] and abs(f[0] - y) < 4 and abs(f[1]) < 0.5:
            same += 1
            i = k // FRAME + 3
            if same >= 3 and not lead[i - 3:i + 1].any() and not sh.press[i - 3:i + 1].any():
                sh.press[i:], sh.want[i:] = lead[i:], trail[i:]
                start, lost, left = begin, 0, None
                rejoined += 1
                continue
        else:
            same = 0
        # after a plan that came too late, give the next one more time
        first, mapped = k // FRAME + wait + (4 if hurry else 0), time.perf_counter()
        hurry = False
        ahead = body.forward(first * FRAME, sh.press, boxes, lo, hi, s.copy())
        x1 = first * FRAME * SPEED / HZ
        old = (int(sh.press[first - 1]), int(sh.press[first - 2]))
        view = sight - x1
        if view < 60:
            late += 1
            continue
        presses = decide_seen(boxes, lambda: known_boxes(True), x1, ahead, view, keep, old, window.range(x + wide))
        if not len(presses):                # no way: hope that what worked before still works
            if crash:
                continue
            presses = lead[first:first + 8].copy() if x < far - 100 else np.array([int(tries) // 2 % 2] * 8, np.int8)
        if len(presses) * FRAME * SPEED / HZ >= view - 10 and not body.through:     # behind a wall there is always a way
            trap = None
        else:
            trap = trap or x
            walls = walls[-60:] + [(tries, x1, view, ahead.copy(), boxes)]
        took = (time.perf_counter() - n[ZERO]) * HZ / FRAME - k // FRAME
        if x + SIGHT < far and keep != 160:     # on a busy computer it has to compare fewer
            calm = calm[-19:] + [took]
            many = min(max(many * min(max(0.08 / (time.perf_counter() - mapped), 0.7), 1.15), 100), MANY)
        else:
            needs = needs[-19:] + [took]
        gone = 0
        if (time.perf_counter() - n[ZERO]) * HZ > (first - 1) * FRAME:      # too slow this time
            late, hurry = late + 1, True
            slow.append((x, (begun - t) * 1000, (mapped - begun) * 1000, (time.perf_counter() - mapped) * 1000))
            # still good if the buttons were the same until now, and a ship joins its path a moment later
            gone = int((time.perf_counter() - n[ZERO]) * HZ) // FRAME + 2 - first
            if len(presses) < gone + 8 or not (ahead[MODE] == SHIP and gone <= 10 or (presses[:gone] == sh.press[first:first + gone]).all()):
                continue
            saves += 1
        if crash:                       # is the new plan any better?
            if (first + len(presses)) * FRAME * SPEED / HZ < crash + 30:
                continue
            start, left, same, bad, saved = 0.0, (round(x), round(y), round(float(w[0]))), 0, 0, saved + 1
        made.append((tries, x, x1, s[Y], s[VY], ahead[Y], len(presses), *np.r_[np.nonzero(np.diff(np.r_[0, presses]))[0], [-1] * 3][:3]))
        way = path_of(ahead, first, presses, old[0], boxes, lo, hi)
        join = joins(way, presses, trail, lead, first) if (left or crash) and x < begin - 100 and not gone else 0
        if join and (first + join) * FRAME * SPEED / HZ < begin:    # the plan leads back to the path that worked
            keys, path = lead.copy(), trail.copy()
            keys[:first], path[:first] = sh.press[:first], sh.want[:first]
            keys[first:first + join], path[first:first + join] = presses[:join], way[:join]
            if not doom(ahead, first * FRAME, join * FRAME + int(LOOK / SPEED * HZ), keys, path, boxes, lo, hi):
                sh.press[first:], sh.want[first:] = keys[first:], path[first:]
                start, lost, left, same, bad = begin, 0, None, 0, 0
                rejoined += 1
                continue
        first, presses, way = first + gone, presses[gone:], way[gone:]
        sh.want[first:first + len(presses)] = way
        sh.press[first:first + len(presses)] = presses
        sh.press[first + len(presses):first + len(presses) + 60] = 0
        plans += 1
        ms.append((time.perf_counter() - begun) * 1000)
    if n[WON]:                          # the last attempt did not end in a crash after all
        exp = before
        print("finished the level", file=out, flush=True)
    known = level.part(0, far + 500)
    if memory:
        np.savez_compressed(memory, sum=known.sum, seen=known.seen, deaths=np.array(exp.deaths).reshape(-1, 2),
                            pads=np.array(exp.pads).reshape(-1, 7), maybe=np.array(exp.maybe).reshape(-1, 3), floors=np.array(exp.floors).reshape(-1, 3), speeds=sh.speeds, blocks=np.array(exp.blocks).reshape(-1, 8), portals=np.array(exp.portals).reshape(-1, 7),
                            halls=np.array(exp.halls).reshape(-1, 3), safe=exp.safe, far=far, press=best, want=flown,
                            whole=np.array([np.r_[v[0], v[1]] for v in whole]))
    np.savez(log.replace(".txt", ".npz"), deaths=np.array(exp.deaths), press=best, far=far, boxes=known.boxes(),
             sure=known.boxes(True), pads=np.array(exp.pads), paths=np.array(paths, object), made=np.array(made),
             walls=np.array([*walls, None], object)[:-1], allow_pickle=True)


# ---------------------------------------------------------------- main
class Helm:
    """Knows where the ship is at any moment: from the last pictures and from what the button did since."""

    def __init__(self):
        self.t, self.y, self.v, self.small = None, 0.0, 0.0, False
        self.keys = [(0.0, False)]              # when the button changed
        self.rest = None                        # the height where it lies on something, and if that is above it

    def key(self, t, down):
        if down != self.keys[-1][1]:
            self.keys = self.keys[-30:] + [(t, down)]

    def lie(self, y, above):
        self.rest = y, above
        self.y, self.v = self.held(self.y, self.v)

    def held(self, y, v):
        """It cannot go through what it lies on."""
        if self.rest is None:
            return y, v
        at, above = self.rest
        return (min(y, at), min(v, 0.0)) if above else (max(y, at), max(v, 0.0))

    def to(self, t, flip):
        """Height and speed at time t."""
        n = int(round((t - self.t) * HZ))
        if n <= 0 or n > HZ:
            return self.y, self.v
        when = self.t + (np.arange(n) + 0.5 - LAG) / HZ         # a button works a little later
        i = np.searchsorted([k[0] for k in self.keys], when) - 1
        return self.held(*glide(self.y, self.v, flip, np.array([k[1] for k in self.keys], np.int64)[np.maximum(i, 0)], float(self.small)))

    def see(self, t, y, v, flip):
        """A picture taken at time t shows the ship at height y. v = its speed if this is the first one."""
        if self.t is None or t - self.t > 0.5:
            self.t, self.y, self.v = t, y, v
            return
        gap = t - self.t
        self.y, self.v = self.to(t, flip)
        self.t, miss = t, y - self.y
        self.y += (1 - np.exp(-gap / 0.020)) * miss
        self.v += (1 - np.exp(-gap / 0.060)) * miss / (0.040 * HZ * K)
        self.y, self.v = self.held(self.y, min(max(self.v, -9.5), 9.5))


class Scroll:
    """Notices the moment the level stops scrolling, which is how a crash looks.

    It checks if the edges in the picture stayed where they were or moved on as they should.
    The middle is left out, because a crash throws pieces around there, and so is everything
    that never moves, like another program's overlay.
    """

    def __init__(self):
        self.old = []                       # time and edges of the last pictures
        self.speed = SPEED
        self.sure = 0

    def edges(self, frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        e = np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0))
        e[e < 40] = 0
        return np.minimum(e, 200)

    def still(self, a, b, gap, fixed):
        """True if b shows the same place as a, a time gap later."""
        shift = max(int(round(gap * self.speed * PX / 4)), 1)
        wide = a.shape[1] - shift
        use = np.r_[0:60, 175:wide]
        now, stay, move = b[:, use] * fixed[:, use], a[:, use], a[:, use + shift]
        size = (now * now).sum()
        if size < 3e5:                      # hardly anything to see
            return False
        stay = (now * stay).sum() / np.sqrt(size * (stay * stay).sum() + 1)
        move = (now * move).sum() / np.sqrt(size * (move * move).sum() + 1)
        if stay <= 0.5 or stay <= move + 0.1:
            return False
        # strong lines in the background move too, only ten times slower
        for k in range(1, max(int(round(shift * 0.15)), 1) + 1):
            slow = a[:, use + k]
            if (now * slow).sum() / np.sqrt(size * (slow * slow).sum() + 1) > stay:
                return False
        return True

    def see(self, t, frame):
        """Takes a quarter-size picture. Returns when the level stopped, or None while it moves."""
        new = self.edges(frame)
        self.old = [v for v in self.old if t - v[0] < 0.6] + [(t, new)]
        back = [v for v in self.old if t - v[0] >= 0.05]
        if not back:
            return None
        early = [v[1] for v in back if t - v[0] > 0.15]
        fixed = np.ones_like(new) if len(early) < 12 else (np.minimum.reduce(early[::len(early) // 3]) == 0).astype(np.float32)
        # flying pieces hide it in some of the pictures, and a repeating pattern can look still now and then
        when, same = None, 0
        for k, (u, e) in enumerate(reversed(back), 1):
            if self.still(e, new, t - u, fixed):
                same += 1
                when = u if same >= 0.7 * k else when
            elif same < 0.4 * k:
                break
        # a repeating pattern can line up with itself once, so several checks must agree
        self.sure = self.sure + 1 if when is not None and t - when >= 0.075 else 0
        return when if self.sure >= 3 else None


class Cut:
    """Notices the moment the game jumps back to the start: from one picture to the next all edges change.

    Some levels never look still, because their wheels and lights go on after a crash.
    """

    def __init__(self):
        self.old = None

    def see(self, frame):
        """Takes a quarter-size picture."""
        e = np.abs(cv2.Sobel(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0))
        e = np.minimum(np.where(e < 40, 0, e), 200)
        old, self.old = self.old, e
        if old is None:
            return False
        size = np.sqrt((e * e).sum() * (old * old).sum())
        return size > 3e5 and (e * old).sum() < 0.45 * size


def strip(frame):
    """The small grey part of a picture that stopped_at compares: right of the player, above the floor."""
    return cv2.cvtColor(cv2.resize(frame[300:660, 680:, :3], (300, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def stopped_at(views, place):
    """Where the level really stopped, looking back after a crash was noticed at place.

    views = places and strips of the last pictures. Measures how far every picture moved on, which is
    exact, but too slow to do all the time. Returns place itself when it is not clear.
    """
    views = [v for v in views if v[0] > place - 260]
    if len(views) < 8:
        return place
    size = views[0][1].shape[::-1]
    fade, x = cv2.createHanningWindow(size, cv2.CV_32F), np.array([v[0] for v in views])
    moved = [abs(cv2.phaseCorrelate(a[1].astype(np.float32), b[1].astype(np.float32), fade)[0][0]) / PX * 2 for a, b in zip(views, views[1:])]
    still = np.array(moved) < 0.3 * np.diff(x)
    for j in range(len(still) - 4):
        if still[j:j + 5].mean() >= 0.8 and still[j:].mean() > 0.7:
            return min(x[j], place) if place - x[j] < 170 else place
    return place


def develop(folder, attempt, film):
    """Writes the pictures before a crash to files."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for x, picture in film:
        cv2.imwrite(f"{folder}/{attempt:03}_{x:07.0f}.jpg", picture)
        time.sleep(0.003)


def main():
    from turn import Turn, search, upright
    from play import Eyes, H, Keys, Stop, TITLE, W, check as watch
    import win32gui
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--eyes", default="eyes_gpu.pt")
    a.add_argument("--attempts", type=int, default=20)
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--log", default="live_log.txt")
    a.add_argument("--pretend", type=int, default=0, help="play this level in pretend.py instead of the real game")
    a.add_argument("--seed", type=int, default=0, help="for --pretend: other colours and other luck")
    a.add_argument("--keep", default="", help="file that keeps what it learned about this level between sessions")
    a.add_argument("--film", default="", help="folder for the pictures of the last two seconds before every crash")
    a = a.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    ctypes.windll.winmm.timeBeginPeriod(1)
    sys.setswitchinterval(0.0005)
    cv2.setNumThreads(1)
    win = None if a.pretend else win32gui.FindWindow(None, TITLE)
    if not a.pretend and (not win or win32gui.GetClientRect(win)[2:] != (W, H)):
        sys.exit("the game must be open in a 1280x720 window")

    class Sight(Eyes):
        """Also finds the player beside its usual place, while a mirror portal turns the picture over."""
        was = None

        def spike(self, f):
            spot = search(f, self.was)
            self.was = spot and spot[1]
            return spot

    check = watch                           # stops the bot when the window is left or F8 is pressed
    sh = Shared()
    clock = Found(sh.speeds)
    n, crashes, found, jobs = sh.n, mp.Queue(), mp.Queue(), mp.Queue()
    helpers = [mp.Process(target=seer, args=(sh.name, a.eyes), daemon=True),
               mp.Process(target=planner, args=(sh.name, a.seed if a.pretend else int(time.time()) % 9999, a.log, a.keep, crashes, found), daemon=True),
               mp.Process(target=scout, args=(sh.name, crashes, found, jobs), daemon=True),
               mp.Process(target=dreamer, args=(sh.name, jobs), daemon=True)]
    for p in helpers:
        p.start()
    if a.pretend:
        import pretend
        eyes = pretend.Eyes(a.pretend, a.seed, a.log.replace(".txt", "_truth.npy"))
        keys, check = pretend.Keys(eyes), lambda: None
    else:
        eyes, keys = Sight(*win32gui.ClientToScreen(win, (0, 0))), Keys()
    eyes.start()
    done, begin, tries = [], time.perf_counter(), 0
    trail, ends, film, views = [], [], deque(maxlen=120), deque(maxlen=60)
    try:
        while n[READY] + n[READY2] < 2:
            check()
            time.sleep(0.05)
        begin = time.perf_counter()
        steer(*glide(0.0, 0.0, 0.0, np.zeros(2, np.int64)), 0.0, 0.0, 0.0)      # the first call is slow
        last, before, start, helm = 0.0, [], None, Helm()

        def push(down):
            keys.set(down)
            now = time.perf_counter()
            helm.key(now, down)
            i = max(int((now - n[ZERO]) * HZ + LAG) + 1, 0)     # the first step that feels it
            sh.did[i:i + HZ] = down

        def hold(w, planned):
            """Steers the ship to where it should be when the button works. planned = the button by the plan."""
            y, v = helm.to(time.perf_counter() + LAG / HZ, w[3])
            if w[1] == 0 and abs(y - w[0]) < 5:             # it should lie on something: press it against that
                helm.lie(w[0], planned != bool(w[3]))
                push(planned)
            else:
                helm.rest = None
                push(bool(steer(y, v, w[0], w[1], w[3])))

        quiet, met = time.perf_counter(), 0
        dead = True                             # first wait for a fresh start
        froze, trail, scroll, ends = None, [], Scroll(), []
        cut, there = Cut(), 0.0                 # there: when the player was last seen
        turn = Turn(eyes)
        while time.perf_counter() - begin < a.seconds and tries <= a.attempts:
            check()
            t, row, spot = eyes.now
            if t == last or eyes.frame is None:
                if not dead:                    # the button has to change exactly on time
                    i = int(((time.perf_counter() - n[ZERO]) * HZ - SPREAD + LAG) / FRAME)
                    if 0 <= i < FRAMES and sh.want[i, 2] != SHIP:
                        push(bool(sh.press[i]))
                    elif 0 <= i < FRAMES and sh.want[i, 4] and helm.t:      # so does the ship, between pictures too
                        hold(sh.want[i].copy(), bool(sh.press[i]))
                time.sleep(0.0003)
                continue
            frame = eyes.frame
            small = frame[::12, ::12, :3].astype(np.int16)
            # compared with a picture 30 ms ago: between two neighbours an empty place hardly changes
            before = [v for v in before if t - v[0] < 0.2] + [(t, small)]
            than = [v[1] for v in before if t - v[0] >= 0.03]
            moved = (abs(small - than[-1]).max(2) > 8).mean() if than else 1.0
            flips, turning = turn.flips, not dead and turn.see(t, spot)
            if turning:
                row = spot[1] if spot else None
            if turn.flips != flips:
                scroll = Scroll()
            if not dead:
                scroll.speed = float(clock.look().speed((t - n[ZERO]) * SPEED))
            stopped = None if dead else scroll.see(t, frame[::4, ::4, :3].copy())
            # the pieces after a crash can look like a player that slides to the other side, but the picture stands still
            if turning and stopped and t - stopped < 0.2:
                stopped = None
            if moved < 0.02:
                froze = froze or t
            if dead:
                if row is not None and not froze:
                    met += 1            # an attempt that was already going on: let it end first
                if cut.see(frame[::4, ::4, :3].copy()) and t - there > 0.15 and met > 20:
                    start = t
                if moved >= 0.02:
                    if froze and t - froze > 0.25 and met > 20:
                        start = t               # it moves again: maybe a new attempt
                    froze = None
                if start and t - start > 0.3:
                    start = None
                if start and row is not None and abs(row - ROW1) < (5 if BEGIN[0] == CUBE else 14):
                    tries += 1
                    if tries > a.attempts:
                        break
                    n[ZERO], n[ALIVE], n[ATTEMPT] = start - START / SPEED, 1, tries
                    dead, start, seen_at, start_at, froze = False, None, t, t, None
                    views.clear()
                    scroll, helm.t = Scroll(), None
                    quiet = t
                elif t - quiet > 8:
                    n[WON] = tries > 0
                    print("no new attempt for 8 seconds: the level is finished, or something is in the way")
                    break
            if not dead:
                x = (t - n[ZERO]) * SPEED
                trail.append((tries, x, np.nan if row is None else row, n[S_FLOOR], keys.down, bool(stopped), sh.press[max(int(x / SPEED * HZ - SPREAD) // FRAME, 0)]))
                if moved >= 0.02:
                    froze = None
                if row is not None:
                    seen_at = t
                    good = x
                half = cv2.resize(frame[..., :3], (640, 360), interpolation=cv2.INTER_AREA)
                if turning:                     # most of the time nothing is where it belongs then
                    half = upright(half, spot[0]) if spot else None
                    if half is None and row is not None:
                        half = np.zeros((360, 640, 3), np.uint8)        # only the player's row can be used
                if len(trail) % 2:
                    views.append((x, strip(frame)))
                if a.film and len(trail) % 2:
                    film.append((x, cv2.resize(frame[..., :3], (640, 360), interpolation=cv2.INTER_AREA)))
                if half is not None:
                    n[TIME], n[ROW] = t, np.nan if row is None else row
                    sh.pic[(int(n[SEQ]) + 1) % 2] = half
                    n[SEQ] += 1
                if turn.flips != flips:
                    print(f"attempt {tries}: the picture turned over at {x:.0f}", flush=True)
                w = sh.want[min(max(int(x / SPEED * HZ) // FRAME, 0), FRAMES - 1)]
                away = w[4] and not 10 < n[S_FLOOR] - w[0] * PX < 710   # it should be out of sight now
                if (stopped and t - start_at > 0.4) or t - seen_at > (AWAY if away else 0.45):
                    if stopped:
                        good = min(good, (stopped - n[ZERO]) * SPEED)
                    good = stopped_at(views, good)
                    ends.append((round(good), round(x), bool(stopped)))
                    keys.set(False)
                    dead, quiet, turn, eyes.small = True, t, Turn(eyes), False
                    n[DEATH], n[ALIVE] = good, 0
                    done.append(good)
                    print(f"attempt {tries}: reached {good:.0f}", flush=True)
                    if a.film:
                        threading.Thread(target=develop, args=(a.film, tries, list(film)), daemon=True).start()
                else:
                    i = min(max(int(((time.perf_counter() - n[ZERO]) * HZ - SPREAD + LAG) / FRAME), 0), FRAMES - 1)
                    w = sh.want[i].copy()
                    helm.small = eyes.small = w[4] > 1
                    if w[4] and w[2] == SHIP and (row is not None or helm.t):
                        if row is not None:
                            helm.see(t, (n[S_FLOOR] - row) / PX, float(w[1]), w[3])
                        hold(w, bool(sh.press[i]))
                    else:
                        helm.t = None
                        push(bool(sh.press[i]))
            there = t if row is not None else there
            last = t
    except Stop as e:
        print("stopped:", e)
    finally:
        keys.set(False)
        eyes.on = False
        eyes.join(12)
        n[ALIVE], n[QUIT] = 0, 1
        for p in helpers:
            p.join(20)
        cv2.imwrite(a.log.replace(".txt", ".png"), eyes.frame[..., :3]) if eyes.frame is not None else None
    np.save(a.log.replace(".txt", "_trail.npy"), np.array(trail, float))
    Path(a.log.replace(".txt", "_ends.txt")).write_text("\n".join(map(str, ends)))
    print(f"{len(done)} attempts, furthest {max(done, default=0):.0f}, {eyes.count / (time.perf_counter() - begin):.0f} pictures a second")
    if done and Path(a.log.replace(".txt", ".npz")).exists():       # where to look first
        from crashes import report
        seen = np.load(a.log.replace(".txt", ".npz"))
        print("this round:", *report(seen["deaths"], seen["boxes"], len(done)), "all rounds:", *report(seen["deaths"], seen["boxes"])[:6], sep="\n  ")
    del n
    sh.mem.unlink()


if __name__ == "__main__":
    main()
