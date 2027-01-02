"""A small copy of Geometry Dash's physics, and a planner that finds safe button presses.

The simulator runs 240 steps a second. The planner may change the button every
FRAME steps, keeps every distinct state it can reach, and picks the route that
stays furthest from danger.
"""
import os

# How the level begins, for levels that do not start as a cube at normal speed: mode, small, units a second, height.
# Has to be known before the compiled functions load: they are kept on disk, separately for every beginning.
BEGIN = [float(v) for v in os.environ.get("GD_BEGIN", "0,0,311.58,15").split(",")]
if BEGIN != [0, 0, 311.58, 15]:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__", "begin_" + "_".join(f"{v:.0f}" for v in BEGIN))

import numpy as np
from numba import njit

HZ = 240
FRAME = 4
SPEED = BEGIN[2]                # units a second; 311.58 is normal speed
K = 54.0 / HZ                   # the game's own time unit, per step
GRAVITY, JUMP = 0.958199, 11.180032
CUBE, SHIP, BALL, UFO, WAVE = 0, 1, 2, 3, 4
CLIMB = SPEED / HZ / K          # the wave goes up or down as fast as it goes forward (small: twice that)
# state columns
Y, VY, MODE, FLIP, GROUND, HELD, FRESH, FLOOR, CEIL, USED, SINCE, FIRED, SMALL, RATE, COINS, LAST, WAS1, WAS2 = range(18)
NS = 18                         # COINS: how many it has taken; LAST: the box of the last one; WAS1, WAS2: what it used before USED
SPEEDS = np.array([251.16, 311.58, 387.42, 468.0, 576.0])       # of the speed portals, units a second
MODE1, SMALL1, Y1 = int(BEGIN[0]), BEGIN[1], BEGIN[3]
GROUND1, CEIL1 = (1.0, 1e9) if MODE1 == CUBE else (0.0, 240.0 if MODE1 == BALL else 300.0)
CELL = 30.0
LATE = 10                       # steps a press may be late without failing
FRAGILE = 400.0                 # cost of a spot where a small timing error is deadly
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
def step(s, x, press, boxes, lo, hi):
    """Moves state s one step to position x. Returns how close danger is (0 = dead)."""
    if s[HELD] == 0 and press:
        s[FRESH] = 1
    elif not press:
        s[FRESH] = 0
    if press:                   # SINCE counts steps since release, or minus the steps held
        s[SINCE] = max(min(s[SINCE], 0) - 1, -99) if s[HELD] else -1
    else:
        s[SINCE] = 1 if s[HELD] else min(s[SINCE] + 1, 99)
    s[HELD] = 1 if press else 0
    s[FIRED] = min(s[FIRED] + 1, 99)    # steps since a press last did something
    up = -1.0 if s[FLIP] else 1.0
    mode, small = int(s[MODE]), s[SMALL] > 0
    half, less = (9.0, 0.8) if small else (15.0, 1.0)       # half its size, and how much weaker it jumps
    if mode == WAVE:
        half = 3.0 if small else 5.0
    tap = mode == UFO and s[FRESH] > 0
    rate = s[RATE]              # how much faster the level moves than at its start: x counts time, see speed.py
    v = s[VY] * up              # speed away from the ground
    if mode == CUBE:
        if s[GROUND] and press:
            v = JUMP * less
            s[FIRED] = 0
            s[GROUND] = 0
            s[FRESH] = 0
        else:
            v = max(v - GRAVITY * K, -15.0)
    elif mode == BALL:
        if s[GROUND] and s[FRESH]:
            s[FLIP] = 0.0 if s[FLIP] else 1.0
            s[FIRED] = 0
            s[FRESH] = 0
            s[GROUND] = 0
            up = -up
            v = -JUMP * 0.3 * less
        else:
            v = max(v - GRAVITY * 0.6 * K, -15.0)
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
        if s[FLIP] and mode == CUBE:
            return 0.0
        if s[VY] < 0:
            s[VY] = 0
        s[GROUND] = 0 if s[FLIP] else 1
    if y >= s[CEIL] - half:
        y = s[CEIL] - half
        if s[VY] > 0:
            s[VY] = 0
        s[GROUND] = 1 if s[FLIP] else 0
    if y > 2000:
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
    for i in range(lo[c], hi[c]):
        l, b, r, t = boxes[i, 1], boxes[i, 2], boxes[i, 3], boxes[i, 4]
        kind = int(boxes[i, 0])
        if kind == 1 or kind == 0 and mode == WAVE:     # any touch kills; the wave only slides along the floor and the ceiling
            gx = max(l - (x + wide), (x - wide) - r) * rate
            gy = max(b - (y + half), (y - half) - t)
            gap = max(gx, gy)
            if gap <= 0:
                return 0.0
            near = min(near, gap)
            continue
        if kind == 0 and mode == SHIP and x + wide <= l < x + 50 and t > under + 1 and b < over - 1:
            near = min(near, max(max(b - (y + half), (y - half) - t), 0.5))   # keep off the fronts of walls
        if x + wide <= l or x - wide >= r or y + half < b or y - half > t:
            continue
        if kind == 5:
            if s[LAST] != i:
                s[LAST] = i
                s[COINS] += 1
            continue
        if kind == 0:           # solid: land on it, or crash into its side
            slack, core, deep = 10.0, 0.3 * half, 0.3 * wide
            top = y - half >= t - slack and s[VY] <= 0
            bottom = y + half <= b + slack and s[VY] >= 0
            if top and (mode != CUBE or not s[FLIP]):
                near = min(near, slack + 1 - (t - y + half))       # a bit lower and it would hit the side
                y = t + half
                s[VY] = 0
                if not s[FLIP]:
                    s[GROUND] = 1
            elif bottom and (mode != CUBE or s[FLIP]):
                near = min(near, slack + 1 - (y + half - b))
                y = b - half
                s[VY] = 0
                if s[FLIP]:
                    s[GROUND] = 1
            elif boxes[i, 5] == 0 and x + deep > l and x - deep < r and y + core > b and y - core < t:
                return 0.0              # not the bricks that break (1): they only carry the player
        elif kind == 2:
            act = int(boxes[i, 5])
            if act >= 30:
                s[RATE] = rate = SPEEDS[act - 30] / SPEED
                wide = half / rate
                continue
            if spent(s, i):
                continue
            s[WAS2], s[WAS1], s[USED] = s[WAS1], s[USED], i
            if act >= 20:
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
                half = (3.0 if small else 5.0) if mode == WAVE else 9.0 if small else 15.0
                wide = half / rate
                if act == CUBE:
                    s[FLOOR], s[CEIL] = 0, 1e9
                else:
                    tall = 240.0 if act == BALL else 300.0
                    base = np.floor((boxes[i, 6] - tall / 2) / 30.0) * 30.0
                    s[FLOOR] = max(0.0, base)
                    s[CEIL] = s[FLOOR] + tall
        else:                   # pads fire on touch, orbs on a fresh press
            if spent(s, i) or (kind == 4 and not s[FRESH]):
                continue
            s[WAS2], s[WAS1], s[USED] = s[WAS1], s[USED], i
            if kind == 4:
                s[FIRED] = 0
            s[FRESH] = 0
            s[GROUND] = 0
            up = -1.0 if s[FLIP] else 1.0
            act = int(boxes[i, 5])
            scale = 0.7 * less if mode == BALL else less
            if act == 2:
                s[FLIP] = 0.0 if s[FLIP] else 1.0
                if kind == 4:       # pushed towards the new ground
                    s[VY] = up * JUMP * (0.3 if mode == BALL else 0.8) * less
                else:
                    s[VY] = up * 6.4 * scale    # measured in pictures of level 10, to 2 units
            elif kind == 3:
                s[VY] = up * (16.0 if act == 0 else 10.4) * (0.6 if mode == BALL else 1.0) * less
            else:
                pink = 0.37 if mode == SHIP else 0.42 if mode == UFO else 0.72
                s[VY] = up * JUMP * (1.0 if act == 0 else pink) * scale
    s[Y] = y
    if tap:                     # a press works once: as a hop, or for a ring
        s[FRESH] = 0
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
