"""A small copy of Geometry Dash's physics, and a planner that finds safe button presses.

The simulator runs 240 steps a second. The planner may change the button every
FRAME steps, keeps every distinct state it can reach, and picks the route that
stays furthest from danger.
"""
import hashlib
import os
from pathlib import Path

import numba
import numpy as np
from numba import njit

# How the level begins, for levels that do not start as a cube at normal speed: mode, small, units a second, height.
BEGIN = [float(v) for v in os.environ.get("GD_BEGIN", "0,0,311.58,15").split(",")]
# Compiled functions are kept on disk, separately for every beginning and for every version of the physics: numba itself
# does not notice when something changes in a file that the compiled one only uses.
_here = Path(__file__).resolve().parent
_version = hashlib.md5(b"".join((_here / f).read_bytes() for f in ("sim.py", "drill.py") if (_here / f).exists())).hexdigest()[:8]
numba.config.CACHE_DIR = str(_here / "__pycache__" / ("_".join([_version] + [f"{v:.0f}" for v in BEGIN] + [os.environ.get("GD_MIRROR", "")])))

HZ = 240
FRAME = 4
SPEED = BEGIN[2]                # units a second; 311.58 is normal speed
K = 54.0 / HZ                   # the game's own time unit, per step
GRAVITY, JUMP = 0.958199, 11.180032
CUBE, SHIP, BALL, UFO, WAVE, ROBOT, SPIDER, SWING = range(8)
HOLD = 66                       # steps for which a robot rises as long as the button is held
CLIMB = SPEED / HZ / K          # the wave goes up or down as fast as it goes forward (small: twice that)
# state columns
Y, VY, MODE, FLIP, GROUND, HELD, FRESH, FLOOR, CEIL, USED, SINCE, FIRED, SMALL, RATE, COINS, LAST, WAS1, WAS2, RAMP, RISE, ASK, GRACE = range(22)
                                # COINS: how many it has taken; LAST: the box of the last one; WAS1, WAS2: what it used before USED
                                # RAMP: whether it is on a ramp; RISE: for how many steps; ASK: a portal for a second player was touched
                                # GRACE: how deep it may be in something deadly without dying: for a first rough look at a hard part
MIRROR = float(os.environ.get("GD_MIRROR", "-1"))               # how fast a second player is when it appears, compared to the first
ONE = 22                        # columns for one player. A second one has the same columns again behind them ...
TWO = 2 * ONE                   # ... and here is the height of the portal that brought it, or 0 when there is only one
NS = TWO + 1
SPEEDS = np.array([251.16, 311.58, 387.42, 468.0, 576.0])       # of the speed portals, units a second
JUMPS = np.array([10.620, 11.180, 11.420, 11.230, 11.230])      # how fast it jumps at each of these speeds ...
PULLS = np.array([0.94222, 0.95820, 0.95556, 0.96000, 0.96000]) # ... and how hard a cube is pulled down
# rings and pads, for cube, ship, ball, UFO, wave, robot (not measured yet, taken from the cube), spider (from the ball), swing (from the ship): how hard they throw. Rings in jumps, pads in the game's own unit.
RINGS = np.array([[1.0, 1.0, 0.7, 1.0, 0.0, 1.0, 0.7], [0.72, 0.37, 0.539, 0.42, 0.0, 0.72, 0.539], [0.4, 0.4, 0.28, 0.4, 0.0, 0.4, 0.28],
                  [0.98, 0.708, 0.688, 0.7156, 0.0, 0.98, 0.688], [1.36, 0.994, 0.926, 1.0085, 0.0, 1.36, 0.926], [0.0] * 7])      # green and red; black is another thing
TINY = RINGS * 0.8                  # the same for small ones, with what was measured
TINY[3, 1:4], TINY[4, 1], TINY[4, 3] = (0.569, 0.548, 0.786), 1.112, 1.074
PADS = np.array([[16.0, 16.0, 9.6, 16.0, 0.0, 16.0, 9.6], [10.4, 5.6, 6.72, 6.4, 0.0, 10.4, 6.72], [6.4, 6.4, 3.84, 6.4, 0.0, 6.4, 3.84],
                 [20.0, 10.08, 12.0, 9.6, 0.0, 20.0, 12.0]])
TINY_PADS = PADS * 0.8
TINY_PADS[3, 1], TINY_PADS[3, 3] = 12.16, 12.544
RINGS, TINY, PADS, TINY_PADS = (np.c_[t, t[:, SHIP]] for t in (RINGS, TINY, PADS, TINY_PADS))
MODE1, SMALL1, Y1 = int(BEGIN[0]), BEGIN[1], BEGIN[3]
GROUND1, CEIL1 = (1.0, 1e9) if MODE1 == CUBE else (0.0, 240.0 if MODE1 == BALL else 300.0)
CELL = 30.0
CLIMBED = 24                    # steps on a ramp after which it throws the player off its end with full force
LATE = 10                       # steps a press may be late without failing
FRAGILE = 400.0                 # cost of a spot where a small timing error is deadly
PRIZE = 80.0                    # what a coin is worth to the planner: some risk, but no crash
MIDDLE = 1.0                    # how much ships and UFOs keep to the middle when nothing else matters
DARK = 10.0                     # what every frame costs where the level was never seen
SLIDE = 15.0                    # how close to danger a ship counts as that slides along something
WOBBLE = 4.0                    # how far off the ship may be when it turns back into a cube
EDGE = 22                       # steps the cube should be able to stay where it lands
SPREAD = 3                      # the planner also flies copies this many steps early and late
SKY = 30.0                      # cost of a frame of falling up past everything there is


def start_state():
    s = np.zeros(NS)
    s[Y], s[GROUND], s[CEIL], s[USED], s[SINCE] = Y1, GROUND1, CEIL1, -1, 99
    s[MODE], s[SMALL], s[RATE], s[LAST], s[WAS1], s[WAS2] = MODE1, SMALL1, 1.0, -1, -1, -1
    return s


def index(boxes, end, begin=0.0):
    """For every 30-unit column from begin to end, the range of boxes that may touch it."""
    n = int(end // CELL) + 3
    lo = np.zeros(n, np.int64)
    hi = np.zeros(n, np.int64)
    skip = int(np.searchsorted(boxes[:, 1], begin - 200)) if begin else 0
    for c in range(max(0, int(begin // CELL) - 2), n):
        a, b = c * CELL - 25, (c + 1) * CELL + 50
        hit = np.nonzero((boxes[skip:, 1] < b) & (boxes[skip:, 3] > a))[0]
        if len(hit):
            lo[c], hi[c] = skip + hit[0], skip + hit[-1] + 1
    return lo, hi


@njit(cache=True)
def thrust(v, press):
    """How much the ship's speed away from the ground changes in one step."""
    falling = v < 2 * GRAVITY               # the game calls it that even when it still rises a little
    if press:
        return (0.5 if falling else 0.4) * GRAVITY * K
    return -(0.8 if falling else 1.2) * 0.4 * GRAVITY * K


@njit(cache=True)
def flown(v, press, mode, small):
    """Speed of a ship or a UFO away from the ground after one step."""
    light = 0.85 if small else 1.0          # small ones change their speed faster
    top = 8.0 / light
    if v > top:                             # thrown by a pad or a ring: nothing holds it back
        return v - (0.8 if press else 1.2) * 0.4 * GRAVITY * K / light
    if mode == UFO:
        v -= (0.8 if v < 2 * GRAVITY else 1.2) * 0.5 * GRAVITY * K / light
    else:
        v += thrust(v, press) / light
    return min(max(v, -0.8 * top), top)


@njit(cache=True)
def spent(s, i):
    """Pads, rings and portals work only once, also when another one came in between."""
    return s[USED] == i or s[WAS1] == i or s[WAS2] == i


@njit(cache=True)
def on_ramp(x, half, rate, box):
    """Where a ramp lifts the player to, and the ramp's top, bottom and steepness, all seen from the ramp's own ground. Kinds:
    0 = ground that rises to the right, 1 = ground that falls, 2 and 3 = ceilings, the same turned over (2 falls, 3 rises).
    4 more = covered with spikes."""
    act, l, r = int(box[5]) % 4, box[1], box[3]
    low, high = (box[2], box[4]) if act < 2 else (-box[4], -box[2])
    steep = (high - low) / ((r - l) * rate)
    slant = half * np.sqrt(1 + steep * steep)               # how far its middle is above the surface
    along = (x - l) / (r - l) * (high - low)
    if act == 0 or act == 3:
        return low + min(along + slant, high - low + half), high, low, steep, slant
    return high + min(slant - along, half), high, low, -steep, slant


@njit(cache=True)
def area(s):
    """Two players have a floor and a ceiling, 9 blocks apart, or 10 if one of them flies, around the portal that brought the second one."""
    a, b = int(s[MODE]), int(s[ONE + MODE])
    tall = 270.0 if (a == CUBE or a == BALL) and (b == CUBE or b == BALL) else 300.0
    s[FLOOR] = s[ONE + FLOOR] = max(0.0, np.ceil((s[TWO] - tall / 2) / 30.0 - 1) * 30.0)
    s[CEIL] = s[ONE + CEIL] = s[FLOOR] + tall


@njit(cache=True)
def turn_round(s):
    s[FLIP] = 0.0 if s[FLIP] else 1.0
    s[VY] *= 0.5
    s[GROUND] = s[RAMP] = s[RISE] = 0


@njit(cache=True)
def across(s, x, half, wide, boxes, lo, hi):
    """Where a spider gets to that jumps: to the closest thing it can stand on above its head, upside down."""
    up = -1.0 if s[FLIP] else 1.0
    best = (s[CEIL] - half) if up > 0 else (s[FLOOR] + half)
    c = int(x // CELL)
    for i in range(lo[c], hi[c]):
        if boxes[i, 0] != 0 or x + wide <= boxes[i, 1] or x - wide >= boxes[i, 3]:
            continue
        if boxes.shape[1] > 7 and (x < boxes[i, 7] or x >= boxes[i, 8]):
            continue
        y = boxes[i, 2] - half if up > 0 else boxes[i, 4] + half
        if (y - s[Y]) * up > -4 and (y - best) * up < 0:
            best = y
    return best


@njit(cache=True)
def move(s, x, press, boxes, lo, hi):
    """Moves one player one step to position x. Returns how close danger is (0 = dead).

    boxes can have three columns more, for what moves or comes and goes: from where to where (x) a box is there, and
    which box stands for all that belong to the same thing. Only then there can be ramps (kind 6) as well."""
    if s[HELD] == 0 and press:
        s[FRESH] = 1
    elif not press:
        s[FRESH] = 0
    if press:                   # SINCE counts steps since release, or minus the steps held
        s[SINCE] = max(min(s[SINCE], 0) - 1, -99) if s[HELD] else -1
    else:
        s[SINCE] = 1 if s[HELD] else min(s[SINCE] + 1, 99)
    s[HELD] = 1 if press else 0
    dash = s[FIRED] < 0 and press       # a dash ring carries it straight on for as long as the button is held
    if not dash:
        s[FIRED] = 99 if s[FIRED] < 0 else min(s[FIRED] + 1, 99)    # steps since a press last did something
    up = -1.0 if s[FLIP] else 1.0
    mode, small = int(s[MODE]), s[SMALL] > 0
    walks = mode == CUBE or mode == ROBOT
    half, less = (9.0, 0.8) if small else (15.0, 1.0)       # half its size, and how much weaker it jumps
    grace = s[GRACE]
    if mode == WAVE:
        half = 3.0 if small else 5.0
    tap = mode == UFO and s[FRESH] > 0
    rate = s[RATE]              # how much faster the level moves than at its start: x counts time, see speed.py
    pace = np.abs(SPEEDS - rate * SPEED).argmin()
    leap = JUMPS[pace]
    v = s[VY] * up              # speed away from the ground
    if dash:
        v, tap = 0.0, False
    elif mode == CUBE:
        if s[GROUND] and press:
            v = leap * less + 0.25 * max(s[RAMP], 0) * max(s[RISE] / CLIMBED, 0.4)
            s[FIRED] = 0
            s[GROUND] = 0
            s[FRESH] = 0
        else:
            v = max(v - PULLS[pace] * K, -15.0)
    elif mode == ROBOT:         # it jumps slowly, but rises as long as the button is held
        if s[GROUND] and s[FRESH]:
            v = leap * 0.5 * less
            s[FIRED] = s[GROUND] = s[FRESH] = 0
        elif not press or s[FIRED] > HOLD:
            s[FIRED] = 99
            v = max(v - PULLS[pace] * 0.9 * K, -15.0)
    elif mode == SPIDER:
        if s[GROUND] and s[FRESH] and 0 <= x // CELL < len(lo):
            s[Y] = across(s, x, half, half / rate, boxes, lo, hi)
            s[FLIP] = 0.0 if s[FLIP] else 1.0
            s[FIRED] = s[FRESH] = 0
            s[GROUND] = 0
            up, v = -up, 0.0
        else:
            v = max(v - GRAVITY * 0.6 * K, -15.0)
    elif mode == BALL:
        if s[GROUND] and s[FRESH]:
            s[FLIP] = 0.0 if s[FLIP] else 1.0
            s[FIRED] = 0
            s[FRESH] = 0
            s[GROUND] = 0
            up = -up
            v = -leap * 0.3 * less
        else:
            v = max(v - GRAVITY * 0.6 * K, -15.0)
    elif mode == SWING:         # every press turns it over, wherever it is
        if s[FRESH]:
            s[FLIP] = 0.0 if s[FLIP] else 1.0
            s[FIRED] = s[FRESH] = 0
            up, v = -up, -0.8 * v
        top = 9.41 if small else 8.0
        v = min(max(v - (0.6 if small else 0.4) * GRAVITY * K, -top), top)
    elif mode == WAVE:
        v = (CLIMB if press else -CLIMB) * (2.0 if small else 1.0) * rate
    else:
        if tap:                 # a UFO hops wherever it is
            v = max(v, 6.8 if small else 7.0)
            s[FIRED] = 0
        v = flown(v, press, mode, small)
    s[VY] = v * up
    s[Y] += s[VY] * K
    s[GROUND] = 0

    near = 30.0
    y = s[Y]
    # floor and ceiling
    if y <= s[FLOOR] + half:
        y = s[FLOOR] + half
        if s[FLIP] and walks:
            return 0.0
        if s[VY] < 0:
            s[VY] = 0
        s[GROUND] = 0 if s[FLIP] else 1
    if y >= s[CEIL] - half:
        y = s[CEIL] - half
        if walks and not s[FLIP]:
            return 0.0
        if s[VY] > 0:
            s[VY] = 0
        s[GROUND] = 1 if s[FLIP] else 0
    if y > 2790:
        return 0.0

    under, over = s[FLOOR], s[CEIL]
    c = int(x // CELL)
    if c < 0 or c >= len(lo):
        s[Y] = y
        if tap:
            s[FRESH] = 0
        return near
    if mode == SHIP:            # what is right below and above it: a ship can slide along that
        for i in range(lo[c], hi[c]):
            if boxes[i, 0] == 0 and boxes[i, 1] < x + half and boxes[i, 3] > x - half:
                if boxes[i, 4] <= y:
                    under = max(under, boxes[i, 4])
                elif boxes[i, 2] >= y:
                    over = min(over, boxes[i, 2])
        gap = min(y - half - under, over - half - y)
        near = min(near, SLIDE if gap < 1 else max(gap, 0.5))
    wide = half / rate
    rich = boxes.shape[1] > 7
    lift, peak, bed, steep, slant = -1e9, 0.0, 1e9, 0.0, 0.0        # of the ramp that it is on
    if rich:
        for i in range(lo[c], hi[c]):
            l, b, r, t = boxes[i, 1], boxes[i, 2], boxes[i, 3], boxes[i, 4]
            if boxes[i, 0] != 6 or x < boxes[i, 7] or x >= boxes[i, 8]:
                continue
            act, spiky = int(boxes[i, 5]) % 4, boxes[i, 5] >= 4
            side = 1.0 if act < 2 else -1.0                 # where its solid part is: -1 = a ceiling
            if mode == WAVE:                                # any touch kills it
                rises = act == 0 or act == 3
                corner = min(max((x + wide if rises else x - wide), l), r)
                part = (corner - l) / (r - l) * (t - b)
                top = (b if side > 0 else -t) + (part if rises else t - b - part)
                tilt = (t - b) / ((r - l) * rate)
                gap = max(max(l - (x + wide), (x - wide) - r) * rate, max(b - (y + half), (y - half) - t),
                          (y * side - half - top) / np.sqrt(1 + tilt * tilt))
                if gap <= -grace:
                    return 0.0
                near = min(near, max(gap, 0.01))
                continue
            more = 4.0 if spiky else 0.0
            if x + wide <= l or x - wide >= r or y + half + more < b or y - half - more > t:
                continue
            want, high, low, slope, lean = on_ramp(x, half, rate, boxes[i])
            deep = want - y * side
            if spiky:
                if deep + more > grace:
                    return 0.0
                near = min(near, max(-deep - more, 0.5))
                continue
            ground = side == up
            if ground:
                bed = min(bed, low)
            if deep <= 0:                                   # it is above the surface
                continue
            if not ground:                                  # above its head: it pushes the player back
                if walks and deep > lean - 6 + grace:
                    return 0.0
                y = want * side
                if s[VY] * side < 0:
                    s[VY] = 0
                continue
            if walks and y * side + half - low < 16:
                continue                                    # it comes from below
            if deep > 12 + grace:
                return 0.0
            climb = s[VY] * side * K / (SPEED * rate / HZ)
            if climb > 0 if s[RAMP] else climb > (slope if slope > 0 else slope / 5):
                continue                                    # it is on its way up, away from it
            if want > lift:
                lift, peak, steep, slant = want, high, slope, lean
        if lift > -1e8:
            y = lift * up
            s[VY] = 0
            s[GROUND] = 1
            s[RISE] = min(s[RISE] + 1, CLIMBED) if s[RAMP] else 1
            s[RAMP] = -1.0
            if steep > 0:
                s[RAMP] = 0.9 * SPEEDS[pace] / 54 * min(1.12 / np.arctan(steep), 1.54) * steep * (1.0 if walks else 0.75)
        else:
            s[RAMP] = s[RISE] = 0
    for i in range(lo[c], hi[c]):
        l, b, r, t = boxes[i, 1], boxes[i, 2], boxes[i, 3], boxes[i, 4]
        kind, me = int(boxes[i, 0]), i
        if rich:
            if kind == 6 or x < boxes[i, 7] or x >= boxes[i, 8]:
                continue
            me = int(boxes[i, 9])
            if kind == 1 and boxes[i, 5] == 4 and spent(s, me):     # only deadly for who did not use its ring
                continue
        if kind == 1 or kind == 0 and mode == WAVE and boxes[i, 5] != 3:     # any touch kills; the wave only slides along the floor and the ceiling
            gx = max(l - (x + wide), (x - wide) - r) * rate
            gy = max(b - (y + half), (y - half) - t)
            gap = max(gx, gy)
            if kind == 1 and boxes[i, 5] == 1 and gap < 30:             # a round one
                round_ = (t - b) / 2
                gx = max(abs(x - (l + r) / 2) - wide, 0) * rate
                gy = max(abs(y - (b + t) / 2) - half, 0)
                gap = np.sqrt(gx * gx + gy * gy) - round_
            if gap <= -grace:
                return 0.0
            near = min(near, max(gap, 0.01))
            continue
        if kind == 0 and mode == SHIP and x + wide <= l < x + 50 and t > under + 1 and b < over - 1:
            near = min(near, max(max(b - (y + half), (y - half) - t), 0.5))   # keep off the fronts of walls
        if x + wide <= l or x - wide >= r or y + half < b or y - half > t:
            continue
        if kind == 5:
            if s[LAST] != me:
                s[LAST] = me
                s[COINS] += 1
            continue
        if kind == 0:           # solid: land on it, or crash into its side
            slack = 7.0 if mode == SHIP or mode == UFO or mode == SWING else 10.0
            core = max(4.5 - grace, 0.5)                # small ones have the same core
            deep = core / rate
            lower = 0.0
            if bed < 1e8:
                edge = t if up > 0 else -b
                if edge < bed + 2:                      # what a ramp stands on does not matter there
                    continue
                if s[RAMP] > 0:                         # its feet are lower than they look
                    slack, lower = 7.0, slant - half
            top = y - half - (lower if up > 0 else 0) >= t - slack and s[VY] <= 0
            bottom = y + half + (lower if up < 0 else 0) <= b + slack and s[VY] >= 0
            if top and (not walks or not s[FLIP]):
                near = min(near, slack + 1 - (t - y + half))       # a bit lower and it would hit the side
                y = t + half
                s[VY] = 0
                if not s[FLIP]:
                    s[GROUND] = 1
            elif bottom and (not walks or s[FLIP]):
                near = min(near, slack + 1 - (y + half - b))
                y = b - half
                s[VY] = 0
                if s[FLIP]:
                    s[GROUND] = 1
            elif walks and boxes[i, 5] >= 5 and (y - half >= t - slack and s[VY] <= 0 if s[FLIP] else y + half <= b + slack and s[VY] >= 0):
                y = t + half if s[FLIP] else b - half       # its head hits something, but that does not hurt here
                s[VY] = 0
                if boxes[i, 5] == 6:                        # and here it turns over
                    s[FLIP], s[GROUND] = 1.0 - s[FLIP], 1
            elif boxes[i, 5] != 1 and x + deep > l and x - deep < r and y + core > b and y - core < t:
                return 0.0              # not the bricks that break (1): they only carry the player
        elif kind == 2:
            act = int(boxes[i, 5])
            if 30 <= act < 50:
                s[RATE] = rate = SPEEDS[act - 30] / SPEED
                wide = half / rate
                continue
            if spent(s, me):
                continue
            s[WAS2], s[WAS1], s[USED] = s[WAS1], s[USED], me
            if act == 70:                           # only to remember that it was there
                continue
            if act == 60:                           # a teleport: to another height, as fast as before
                y = boxes[i, 6]
                s[GROUND] = s[RAMP] = s[RISE] = 0
            elif act >= 50:
                s[ASK] = max(boxes[i, 6], 1.0) if act == 50 else -1.0
            elif act >= 20:
                s[SMALL] = 1.0 if act == 21 else 0.0
                small = act == 21
                half, less = (9.0, 0.8) if small else (15.0, 1.0)
                if mode == WAVE:
                    half = 3.0 if small else 5.0
                wide = half / rate
            elif act >= 10:
                flip = 1.0 if act == 11 else 0.0
                if flip != s[FLIP]:
                    s[FLIP] = flip
                    s[VY] *= 0.5
            elif act != mode:
                if act == SHIP or mode == SHIP or act == UFO or mode == UFO:
                    s[VY] *= 0.5        # the ball's portal keeps the full speed
                s[MODE] = act
                mode = act
                walks = mode == CUBE or mode == ROBOT
                s[FIRED] = 99
                half = (3.0 if small else 5.0) if mode == WAVE else 9.0 if small else 15.0
                wide = half / rate
                if walks or boxes[i, 5] > act:      # the .5 of free ones
                    s[FLOOR], s[CEIL] = 0, 1e9
                else:
                    tall = 240.0 if act == BALL else 270.0 if act == SPIDER else 300.0
                    s[FLOOR] = max(0.0, np.ceil((boxes[i, 6] - tall / 2) / 30.0 - 1) * 30.0)
                    s[CEIL] = s[FLOOR] + tall
        else:                   # pads fire on touch, orbs on a fresh press
            if spent(s, me) or (kind == 4 and not s[FRESH]):
                continue
            s[WAS2], s[WAS1], s[USED] = s[WAS1], s[USED], me
            if kind == 4 or mode == ROBOT or s[FIRED] < 0:
                s[FIRED] = 99 if mode == ROBOT or kind == 3 else 0
            s[FRESH] = 0
            s[GROUND] = 0
            act = int(boxes[i, 5])
            if kind == 4 and act == 8:          # a switch. The next one can be a trap that it must not touch with the same press
                if x > (l + r) / 2:
                    return 0.0
                continue
            if kind == 4 and act == 9:          # a trap
                return 0.0
            if kind == 4 and act >= 10:         # the spider's rings, for everyone: 10 to what is above, 11 to what is below
                s[FLIP] = 0.0 if act == 10 else 1.0
                y = across(s, x, half, wide, boxes, lo, hi)
                s[FLIP], s[VY] = 1.0 - s[FLIP], 0
                continue
            if kind == 4 and act >= 6:          # dash rings. The second kind turns it over as well
                s[FIRED], s[VY] = -1, 0
                if act == 7:
                    s[FLIP] = 0.0 if s[FLIP] else 1.0
                continue
            if kind == 4 and act == 3 and mode != WAVE:             # green ones turn it over and let it jump from its new ground
                s[FLIP] = 0.0 if s[FLIP] else 1.0
            away = -1.0 if s[FLIP] else 1.0
            if kind == 4 and act == 5:                              # black ones throw it at its ground
                s[VY] = -15.0 * away
            elif kind == 4:
                s[VY] = away * leap * (TINY[act, mode] if small else RINGS[act, mode])
            else:
                s[VY] = away * (TINY_PADS[act, mode] if small else PADS[act, mode])
            if act == 2:            # blue ones throw it at its new ground
                s[FLIP] = 0.0 if s[FLIP] else 1.0
    if s[RAMP] > 0 and s[GROUND] and y * up >= peak + half - 0.01:      # it has reached the top: that throws it into the air
        s[VY] = s[RAMP] * max(s[RISE] / CLIMBED, 0.4) * up
        s[GROUND] = s[RAMP] = s[RISE] = 0
    s[Y] = y
    if tap:                     # a press works once: as a hop, or for a ring
        s[FRESH] = 0
    return near


@njit(cache=True)
def step(s, x, press, boxes, lo, hi):
    """Moves state s one step to position x, with its second player if there is one. Returns how close danger is (0 = dead)."""
    if s[TWO] == 0:
        near = move(s, x, press, boxes, lo, hi)
        if s[ASK] > 0 and near > 0:             # here comes the second one: the same, but it falls the other way
            s[TWO] = s[ASK]
            s[ONE:TWO] = s[:ONE]
            p, q = s[:ONE], s[ONE:TWO]
            turn_round(q)
            q[VY] = MIRROR * p[VY]
            q[USED] = q[WAS1] = q[WAS2] = -1
            area(s)
        s[ASK] = s[ONE + ASK] = 0
        return near
    p, q = s[:ONE], s[ONE:TWO]
    was, modes, near = p[FLIP], (p[MODE], q[MODE]), move(p, x, press, boxes, lo, hi)
    if near <= 0:
        return 0.0
    # two of a kind always fall in opposite directions, only balls are free
    if p[FLIP] != was and p[FLIP] == q[FLIP] and p[MODE] == q[MODE] and p[MODE] != BALL:
        turn_round(q)
    for c in (RATE, LAST, COINS):
        q[c] = p[c]
    was, near = q[FLIP], min(near, move(q, x, press, boxes, lo, hi))
    if near <= 0:
        return 0.0
    if q[FLIP] != was and p[FLIP] == q[FLIP] and p[MODE] == q[MODE] and p[MODE] != BALL:
        turn_round(p)
    for c in (RATE, LAST, COINS):
        p[c] = q[c]
    if p[MODE] == BALL and q[MODE] == BALL and p[FLIP] == q[FLIP] and (p[GROUND] or q[GROUND]):
        if abs(p[Y] - q[Y]) < (9 if p[SMALL] else 15) + (9 if q[SMALL] else 15) + 5:        # one rolls, the other falls on it
            o = q if p[GROUND] else p
            turn_round(o)
            o[VY] = 2.0 if o[FLIP] else -2.0
    if p[ASK] < 0 or q[ASK] < 0:                # only the one that touched the portal stays
        if p[ASK] >= 0:
            p[:] = q
        s[ONE:NS] = 0
        if p[MODE] == CUBE or p[MODE] == ROBOT:
            p[FLOOR], p[CEIL] = 0, 1e9
    elif p[MODE] != modes[0] or q[MODE] != modes[1]:
        area(s)
    p[ASK] = q[ASK] = 0
    return near


@njit(cache=True)
def expand(states, old, cost, x0, boxes, lo, hi, comfort, toggle, weight=1.0, roof=1e9):
    """Tries the button up and down for one frame from every state. weight = how much risks count here,
    roof = above this there is nothing to land on.

    Each state holds three players: early, on time and late. old holds the last two
    buttons, which the later players are still reacting to.
    """
    n = len(states)
    out = np.empty((2 * n, 3, NS))
    past = np.empty((2 * n, 2), np.int64)
    score = np.empty(2 * n)
    parent = np.empty(2 * n, np.int64)
    m = 0
    for i in range(n):
        for press in (0, 1):
            trio = states[i].copy()
            s = trio[1]
            total = cost[i]
            if press != old[i, 0]:
                total += toggle
            if press and s[MODE] != SHIP:
                total += 0.05       # no pointless holding
            first = trio[0]
            if not press and first[HELD] and first[SINCE] > -12 and s[MODE] != WAVE:
                total += 20.0 * (12 + first[SINCE]) / 12 + 5    # very short tap
            if press and not first[HELD] and (s[MODE] == CUBE or s[MODE] == BALL) and s[GROUND]:
                late = s.copy()         # would a slightly late press still work?
                for k in range(LATE):
                    if step(late, x0 + (k + 1) * SPEED / HZ, 0, boxes, lo, hi) <= 0 or not late[GROUND]:
                        total += 60.0 * (LATE - k) / LATE
                        break
            alive = True
            flying = s[MODE] == SHIP
            for k in range(FRAME):
                was, used = s[GROUND], s[USED]
                x = x0 + (k + 1) * SPEED / HZ
                button = old[i, 0] if k < SPREAD else press
                if not button and s[HELD] and s[MODE] != SHIP and s[FIRED] < 12:
                    total += 6.0 * (12 - s[FIRED])      # let go too soon after it worked
                near = step(s, x, button, boxes, lo, hi)
                if near <= 0:
                    alive = False
                    break
                room = 25.0 if s[MODE] == SHIP or s[MODE] == WAVE else comfort
                if near < room:
                    total += (room - near) ** 2 * (0.1 if s[MODE] == SHIP or s[MODE] == WAVE else 1.0)
                if s[USED] != used and boxes[int(s[USED]), 0] == 4 and s[SINCE] > -10:
                    total += 6.0 * (10 + s[SINCE])      # better to press well before an orb
                if s[MODE] == SHIP:
                    total += 0.25 * s[VY] ** 2          # gentle flight leaves room to correct
                if s[MODE] == SHIP or s[MODE] == UFO or s[MODE] == WAVE:   # in the middle every way is still open
                    total += MIDDLE * ((s[Y] - (s[FLOOR] + s[CEIL]) / 2) / 150) ** 2
                if (s[MODE] == CUBE or s[MODE] == BALL) and s[GROUND] and not was:
                    edge = s.copy()                     # landing on the last bit of a block: risky
                    for j in range(EDGE):
                        if step(edge, x + (j + 1) * SPEED / HZ, 0, boxes, lo, hi) <= 0 or not edge[GROUND]:
                            total += 100.0 * (EDGE - j) / EDGE
                            break
                if s[MODE] == CUBE and s[GROUND] and not was and 0 < s[SINCE] < 14:
                    total += 60.0 * (14 - s[SINCE]) / 14    # let go just before landing: risky
            if s[FLIP] and s[MODE] != SHIP and s[Y] > roof and s[CEIL] > 1e8:
                total += SKY
            for j in (0, 2):
                if not alive:
                    break
                other = trio[j]
                if s[MODE] == SHIP:         # the ship steers itself back on course
                    other[:] = s
                    other[HELD] = press if j == 0 else old[i, 0]
                    continue
                if flying:                  # the real ship arrives a bit higher or lower
                    other[:] = s
                    other[HELD] = press if j == 0 else old[i, 0]
                    other[Y] += WOBBLE if j == 0 else -WOBBLE
                    continue
                for k in range(FRAME):
                    if j == 0:
                        b = press
                    else:
                        b = old[i, 1] if k < 2 * SPREAD - FRAME else old[i, 0]
                    if step(other, x0 + (k + 1) * SPEED / HZ, b, boxes, lo, hi) <= 0:
                        total += FRAGILE
                        other[:] = s
                        other[HELD] = press if j == 0 else old[i, 0]
                        break
                if other[MODE] != s[MODE] or other[FLIP] != s[FLIP]:
                    total += 2.0
                elif abs(other[Y] - s[Y]) > 45:
                    total += 5.0            # a small timing error leads somewhere else
            if alive:
                total -= PRIZE * max(s[COINS] - states[i, 1, COINS], 0)
                out[m] = trio
                past[m, 0], past[m, 1] = press, old[i, 0]
                score[m] = total if weight == 1.0 else cost[i] + (total - cost[i]) * weight
                parent[m] = i * 2 + press
                m += 1
    return out[:m], past[:m], score[:m], parent[:m]


def roofs(boxes, x, end):
    """For every column, the highest place where a player that falls up could land somewhere around there.

    Where there are no blocks it should stay near the rings and portals.
    """
    out = np.full(int(end // CELL) + 3, 1e9)
    solid = boxes[(boxes[:, 0] != 1) & (boxes[:, 0] != 5) & (boxes[:, 3] > x - 200) & (boxes[:, 1] < end + 430)][:, :5].copy()
    other = solid[:, 0] != 0
    solid[other, 2] = (solid[other, 2] + solid[other, 4]) / 2 + 35
    for c in range(max(int(x // CELL), 0), len(out)):
        near = solid[(solid[:, 3] > c * CELL - 200) & (solid[:, 1] < c * CELL + 400), 2]
        if len(near):
            out[c] = near.max() - 15
    return out


def extremes(y, v):
    """Which ships are the lowest and the highest at each speed, and the fastest down and up at each height."""
    out = []
    for value, group in ((y, np.round(v / 1.5)), (v, np.round(y / 15))):
        by = np.lexsort((value, group))
        new = np.r_[True, np.diff(group[by]) != 0]
        out += [by[new], by[np.r_[new[1:], True]]]
    return np.unique(np.concatenate(out))


def plan(boxes, end, start=None, x=0.0, comfort=8.0, toggle=0.3, keep=6000, old=(0, 0), wary=None, dark=None):
    """old: the last two buttons before the start. wary: for every column how much risks count there. dark: for every column how low and how high it was ever seen. Best button for every frame until end. Returns (presses, furthest x, reached end)."""
    lo, hi = index(boxes, end, x)
    roof = roofs(boxes, x, end)
    states = np.repeat((start_state() if start is None else start)[None], 3, 0)[None].copy()
    old = np.array([old], np.int64)
    cost = np.zeros(1)
    history = []
    while x < end:
        trio, past, score, parent = expand(states, old, cost, x, boxes, lo, hi, comfort, toggle,
                                            1.0 if wary is None else wary[int(x // CELL)], roof[int(x // CELL)])
        if not len(trio):
            break
        if dark is not None:            # nobody knows what is there, and it is often spikes
            low, high = dark[min(int(x // CELL), len(dark) - 1)]
            score = score + DARK * ((trio[:, 1, Y] - 15 < low) | (trio[:, 1, Y] + 15 > high))
        order = np.argsort(score, kind="stable")
        trio, past, score, parent = trio[order], past[order], score[order], parent[order]
        new = trio[:, 1]
        key = np.column_stack([np.round(new[:, Y] * 1.0), np.round(new[:, VY] * 2),
                               new[:, MODE] + 5 * new[:, SMALL], new[:, [FLIP, GROUND, HELD, FRESH]],
                               past, np.clip(new[:, SINCE], -12, 14) // 4 + 3,
                               np.minimum(new[:, FIRED], 12) // 4,
                               # where the early and late copies are matters too
                               np.clip((trio[:, 0, Y] - new[:, Y]) / 5, -20, 20).round() + 20,
                               np.clip((trio[:, 2, Y] - new[:, Y]) / 5, -20, 20).round() + 20,
                               np.round((trio[:, 0, VY] - new[:, VY]) / 4) + 10,
                               np.round((trio[:, 2, VY] - new[:, VY]) / 4) + 10]).astype(np.int64)
        code = np.zeros(len(key), np.int64)
        for col in key.T:
            code = code * 4099 + col        # wraps around, which is fine for a hash
        _, first = np.unique(code, return_index=True)
        first = np.sort(first)
        if len(first) > keep:       # keep the best few at every height, so no path is forgotten
            q = new[first]
            group = (np.round(q[:, Y] / 10) * 10 + q[:, MODE] * 2 + q[:, FLIP]).astype(np.int64)
            by = np.argsort(group, kind="stable")
            g = group[by]
            begin = np.maximum.accumulate(np.where(np.r_[True, g[1:] != g[:-1]], np.arange(len(g)), 0))
            rank = np.empty(len(g), np.int64)
            rank[by] = np.arange(len(g)) - begin
            best = np.argsort(rank, kind="stable")[:keep]
            ship = np.nonzero((q[:, MODE] == SHIP) | (q[:, MODE] == UFO))[0]
            if len(ship):               # a steep dive or climb costs a lot, but it may be the only way
                best = np.union1d(best, ship[extremes(q[ship, Y], q[ship, VY])])
            first = first[np.sort(best)]
        states, old, cost = trio[first], past[first], score[first]
        history.append(parent[first])
        x += FRAME * SPEED / HZ
    presses = []
    if history:
        i = int(np.argmin(cost))
        for h in reversed(history):
            presses.append(int(h[i]) & 1)
            i = int(h[i]) >> 1
    return np.array(presses[::-1], np.int8), x, x >= end


@njit(cache=True)
def steer(y, vy, want_y, want_vy, flip):
    """Ship control: hold the button when the ship will soon be below the planned path
    (above it while gravity is upside down, because the button then pushes down)."""
    high = (y - want_y) + 6.0 * (vy - want_vy)
    return 1 if (high > 0 if flip else high < 0) else 0


@njit(cache=True)
def glide(y, v, flip, buttons, small=0.0):
    """Height and speed of a ship after one step for every one of these buttons."""
    up = -1.0 if flip else 1.0
    v *= up
    for b in buttons:
        v = flown(v, b, SHIP, small > 0)
        y += v * up * K
    return y, v * up


@njit(cache=True)
def retrace(ks, ys, mode, flip, keys, boxes, lo, hi, small=0.0, rate=1.0):
    """How far heights ys, seen at steps ks, are from the best flight of a player that moves this way.

    keys = the button for every step after ks[0]. Returns the average error and the state at the end.
    """
    best, speed, end = 1e9, 0.0, np.zeros(NS)
    end[RATE] = rate
    for wide, many in ((1.6, 10), (0.4, 4)):
        middle = speed
        for i in range(-many, many + 1):
            s = np.zeros(NS)
            s[Y], s[VY], s[MODE], s[FLIP] = ys[0], middle + i * wide, mode, flip
            s[CEIL], s[USED], s[SINCE], s[HELD], s[SMALL], s[RATE] = 1e9, -1, 99, keys[0], small, rate
            s[LAST] = s[WAS1] = s[WAS2] = -1
            off, j = 0.0, 1
            for k in range(int(ks[0]), int(ks[-1])):
                if step(s, (k + 1) * SPEED / HZ, int(keys[k - int(ks[0])]), boxes, lo, hi) <= 0:
                    off = 1e9
                    break
                while j < len(ks) and ks[j] <= k + 1:
                    off += (s[Y] - ys[j]) ** 2
                    j += 1
            off = np.sqrt(off / max(len(ks) - 1, 1))
            if off < best:
                best, speed, end = off, middle + i * wide, s
    return best, end


@njit(cache=True)
def chase(ks, ys, flip, small=0.0):
    """How far a ship stays from heights ys, seen at steps ks, when it follows them as well as it can."""
    best = 1e9
    for first in range(-6, 9, 2):
        y, v, off, j = ys[0], float(first), 0.0, 1
        for k in range(int(ks[0]), int(ks[-1])):
            while ks[j] <= k:
                j += 1
            want = (ys[j] - ys[j - 1]) / (ks[j] - ks[j - 1])
            to = ys[j - 1] + want * (k - ks[j - 1])
            y, v = glide(y, v, flip, np.array([steer(y, v, to, want / K, flip)]), small)
            if ks[j] == k + 1:
                off += (y - ys[j]) ** 2
        best = min(best, np.sqrt(off / (len(ks) - 1)))
    return best


@njit(cache=True)
def doom(start, k, n, press, want, boxes, lo, hi):
    """Where the player crashes if it goes on with these buttons for n more steps from step k, or 0.

    A ship is steered along the path instead: want = height, speed, mode, upside down and if there
    is a path at all, for every frame.
    """
    s = start.copy()
    for j in range(k, k + n):
        i = max(j - SPREAD, 0) // FRAME
        if i >= len(press):
            break
        button = int(press[i])
        if s[MODE] == SHIP:
            if not want[i, 4]:
                break
            button = int(steer(s[Y], s[VY], want[i, 0], want[i, 1], want[i, 3]))
        x = (j + 1) * SPEED / HZ
        if step(s, x, button, boxes, lo, hi) <= 0:
            return x
    return 0.0


@njit(cache=True)
def fly(presses, want, shifts, noise, lag, boxes, lo, hi):
    """Plays a plan with every button change moved by its own shift. Ship sections
    are steered using late, noisy height readings. Returns the x reached."""
    s = np.zeros(NS)
    s[Y], s[GROUND], s[CEIL], s[USED], s[SINCE] = Y1, GROUND1, CEIL1, -1, 99
    s[MODE], s[SMALL], s[RATE], s[LAST], s[WAS1], s[WAS2] = MODE1, SMALL1, 1.0, -1, -1, -1
    x, now, change = 0.0, 0, 0
    n = len(presses) * FRAME
    ys, vs = np.zeros(n + 1), np.zeros(n + 1)
    edges = [i for i in range(1, len(presses)) if presses[i] != presses[i - 1]]
    for k in range(n):
        while change < len(edges) and k >= edges[change] * FRAME + SPREAD + shifts[change]:
            now = presses[edges[change]]
            change += 1
        press = now
        if s[MODE] == SHIP and k > lag:
            if k % 2 == 0:
                held = steer(ys[k - lag] + noise[k], vs[k - lag], want[k - lag, 1], want[k - lag, 3], s[FLIP])
            press = held
        else:
            held = now
        x += SPEED / HZ
        if step(s, x, press, boxes, lo, hi) <= 0:
            return x
        ys[k + 1], vs[k + 1] = s[Y], s[VY]
    return x


def trace(boxes, end, presses):
    """The planned path: x, y, button, vertical speed, mode, floor, upside down, small for every step."""
    lo, hi = index(boxes, end)
    s, x, out = start_state(), 0.0, []
    for k in range(len(presses) * FRAME):
        p = int(presses[max(k - SPREAD, 0) // FRAME])
        x += SPEED / HZ
        if step(s, x, p, boxes, lo, hi) <= 0:
            return np.array(out)
        out.append((x, s[Y], p, s[VY], s[MODE], s[FLOOR], s[FLIP], s[SMALL]))
    return np.array(out)


def sturdiness(boxes, end, presses, spread=1.5, tries=200, seed=0):
    """Plays the plan with random timing errors. Returns (share finished, where it failed)."""
    lo, hi = index(boxes, end)
    rng = np.random.default_rng(seed)
    n = int((np.diff(presses) != 0).sum())
    want = trace(boxes, end, presses)
    if not len(want):
        return 0.0, [0.0] * tries
    want = np.vstack([want, np.repeat(want[-1:], len(presses) * FRAME + 1 - len(want), 0)])
    xs = [fly(presses, want, np.round(rng.normal(rng.normal(0, spread / 2), spread, n)),
              rng.normal(0, 1.0, len(want)), 4, boxes, lo, hi) for _ in range(tries)]
    done = len(presses) * FRAME * SPEED / HZ - 2
    fails = [x for x in xs if x < done]
    return 1 - len(fails) / tries, sorted(fails)


if __name__ == "__main__":
    import argparse
    import json
    import time
    from pathlib import Path

    from levels import Level
    a = argparse.ArgumentParser()
    a.add_argument("levels", type=int, nargs="+")
    a.add_argument("--comfort", type=float, default=8.0)
    a = a.parse_args()
    for n in a.levels:
        lv = Level(n)
        t = time.time()
        p, x, ok = plan(lv.boxes, lv.end, comfort=a.comfort)
        share, fails = sturdiness(lv.boxes, lv.end, p)
        spots, counts = np.unique(np.round(np.array(fails) / 50) * 50, return_counts=True)
        worst = sorted(zip(counts.tolist(), spots.tolist()), reverse=True)[:6]
        if ok:
            out = Path(__file__).parent / "routes" / f"{n}.json"
            out.parent.mkdir(exist_ok=True)
            old = json.loads(out.read_text()).get("sturdy", -1) if out.exists() else -1
            typical = float(np.mean([min(f, lv.end) for f in fails] + [lv.end] * round(200 * share))) / lv.end
            if share + typical > old:       # keep the sturdiest route found so far
                out.write_text(json.dumps({"sturdy": share + typical, "comfort": a.comfort,
                                           "presses": "".join(map(str, p))}))
        print(f"level {n} comfort {a.comfort}: {'route found' if ok else 'stuck'} at {100 * x / lv.end:.0f}% "
              f"(x={x:.0f}), {int((np.diff(p) == 1).sum())} presses, {time.time() - t:.1f}s, "
              f"finishes {100 * share:.0f}% with timing errors, weak spots (count, x) {worst}", flush=True)
