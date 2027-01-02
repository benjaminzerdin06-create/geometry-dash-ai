"""Learns a level by heart before playing it: the safest button for everything the player can be doing at any moment.

    python drill.py 13 15 [--coin 0.1] [--tries 400]     # learn levels, then play them with mistakes in the timing

It goes through the level twice. First forwards: from all that the player can be doing at one moment to
all that it can be doing 1/60 s later, with the button changed or not, and a little early or late. Then
backwards: how likely does it get to the end from there, if it always does what is best? That needs the
map of the whole level, so it is for levels that were practised before. New ones are for live.py.

Heights and speeds lie on a grid. What flies is between the points of it, so it counts as a mix of the
four points around it: taking only the closest one would let it win a little height in every step that
the real one does not get. What jumps follows a few curves, and those are kept exactly as they are, unless
there are too many, like right after a ship has turned back into a cube.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from levels import PORTAL, Level
from sim import (BALL, CEIL, COINS, CUBE, FIRED, FLIP, FLOOR, FRAME, FRESH, GRACE, GROUND, HELD, HOLD, HZ, LAST, MODE, NS, ONE, RAMP, RATE, RISE, ROBOT, SPIDER, SINCE,
                 SMALL, SPEED, SPREAD, TWO, USED, VY, WAS1, WAS2, WAVE, Y, index, start_state, step, SHIP, UFO)
from speed import Clock

HERE = Path(__file__).parent
SKILLS = HERE / "data" / "skills"
AIM = 2                         # a new button should work this many steps after the start of a frame
BASE = SPREAD - AIM             # frame i begins at step FRAME * i + BASE: then its button is press[i] everywhere else too
LUCK = np.array([0.04, 0.14, 0.60, 0.14, 0.08])     # how likely it works after 0, 1, 2, 3 steps, or not in this frame at all
WAYS = FRAME + 1                # the same button, or the other one after 0, 1, 2 or 3 steps
ODDS = np.array([0.88, 0.03, 0.03, 0.03, 0.03], np.float32)     # how often someone who knows nothing would do each of these
CAP = 250000                    # different things that the player can be doing at one moment, at most
PAIRS = int(os.environ.get("GD_PAIRS", 10000))      # the same for two players: there only some of all that are nearly the same are followed
ROOM, PUSH = 8.0, 2.0           # nearly the same: both heights and both speeds differ by less than this
CELLS = 1 << 18
FAR = 60.0                      # from here on it is not like the closest one that it knows any more
GENTLE = float(os.environ.get("GD_GENTLE", 0))                    # how deep they may be in something deadly when the trainer looks for the first time where a way could be
FIRM = 0.002                    # how much better something has to be to be chosen nearly always (then it is 4 times this)
ROUNDS = int(os.environ.get("GD_ROUNDS", 0))        # how often it goes through a level with two players again
POWER = float(os.environ.get("GD_POWER", 0.15))
MANY = 6000                     # from so many on, what jumps is not followed exactly any more
PARTS = 16                      # the work of joining them is split in so many parts
SLOTS = 1 << 15                 # places in the list of each part
BASES = 1 << 16
LEAST = 0.02                    # a point of the grid that counts for less than this is left out
OFF = 1 << 19


# ---------------------------------------------------------------- what counts as the same
@njit(cache=True)
def grid(s, rough):
    """How far apart the points of the grid are in height and speed, and whether it mixes them."""
    mode = int(s[MODE])
    if mode == WAVE:
        return 1.0, 1e9, True
    if mode == ROBOT and not rough:
        return 0.5, 0.25, False
    if (mode == CUBE or mode == BALL or mode == SPIDER) and not rough:
        return (0.5, 0.25, False) if s[TWO] else (0.1, 0.05, False)
    return (3.0, 0.6, True) if s[TWO] else (2.0, 0.4, True)


@njit(cache=True)
def second(s, soft):
    """Height and speed of the second player, as the list of sorts has them. While both fly, they move in opposite ways,
    so their sum stays the same: that keeps the list short."""
    q = s[ONE:]
    if soft:
        return q[Y] + s[Y], 0.0 if s[MODE] == WAVE else q[VY] + s[VY]
    return q[Y], q[VY]


@njit(cache=True)
def tidy(s, x, boxes):
    """Forgets what cannot matter any more, so that more players count as the same."""
    for o in range(0, TWO if s[TWO] else ONE, ONE):
        for c in (USED, WAS1, WAS2, LAST):
            u = int(s[o + c])
            if u >= 0 and boxes[u, 3] < x - 40:
                s[o + c] = -1
        s[o + SINCE] = 99
        if (s[o + FIRED] >= 0 or not s[HELD]) and (s[o + MODE] != ROBOT or not s[HELD] or s[o + GROUND] or s[o + FIRED] > HOLD):
            s[o + FIRED] = 99
        s[o + COINS] = 0


@njit(cache=True)
def kind_of(s):
    """What the player is, apart from its height and speed, as one number."""
    k = np.int64(s[MODE] + 8 * s[FLIP] + 16 * s[GROUND] + 32 * s[HELD] + 64 * s[FRESH] + 128 * s[SMALL] + 256 * np.floor(s[FLOOR] / 30))
    if s[FIRED] < 0:                                # a dash ring carries it
        k += 1 << 18
    elif s[MODE] == ROBOT and s[FIRED] <= HOLD:     # it is still rising
        k += 1 << 19
    if s[TWO]:
        q = s[ONE:]
        k += np.int64(1 + q[MODE] + 8 * q[FLIP] + 16 * q[GROUND] + 32 * q[FRESH] + 64 * q[SMALL]) << 20
    return k


@njit(cache=True)
def mix(h):
    h = (h ^ (h >> 31)) * -7046029254386353131
    h = (h ^ (h >> 29)) * -4417276706812531889
    return h ^ (h >> 32)


@njit(cache=True)
def sort_of(s):
    """Like kind_of, with what it used last, and the ceiling and the speed of the level."""
    h = kind_of(s) * 1000003 + mix(np.int64(s[USED])) + mix(np.int64(s[WAS1])) + mix(np.int64(s[WAS2]))
    h = (h * 1000003 + np.int64(s[LAST])) * 1000003 + np.int64(min(s[CEIL], 1e6))
    h = mix(h * 1000003 + np.int64(np.round(s[RATE] * 1000)))
    if s[MODE] == ROBOT or s[FIRED] < 0:
        h = mix(h + np.int64(s[FIRED]))
    if s[RAMP]:
        h = mix(h + np.int64(np.round(s[RAMP] * 1000)) * 1000003 + np.int64(s[RISE]))
    if s[TWO]:
        q, (qy, qv, soft) = s[ONE:], grid(s, False)
        y, v = second(s, soft)
        h = mix(h + mix(np.int64(q[USED])) + mix(np.int64(q[WAS1])) + mix(np.int64(q[WAS2])) + np.int64(np.round(q[RAMP] * 1000)) * 1000003 + np.int64(q[RISE]))
        h = mix(h + np.int64(np.round(y / min(qy, 1.0))) * 1000003 + (np.int64(np.round(v / qv)) if qv < 1e8 else 0))
    return h


@njit(cache=True)
def cell_of(s):
    """The same number for all that are nearly the same."""
    h, (_, _, soft) = kind_of(s), grid(s, False)
    y, v = second(s, soft)
    for a in (s[Y] / ROOM, s[VY] / PUSH, y / (6.0 if soft else ROOM), v / (0.7 if soft else PUSH)):     # sums hardly change, so they matter more
        h = mix(h * 1000003 + np.int64(np.floor(a)))
    return h


@njit(cache=True)
def find_sort(h, sh, sid):
    """Its number in the list of sorts, or -1."""
    p = h & (len(sh) - 1)
    while sid[p] >= 0:
        if sh[p] == h:
            return sid[p]
        p = (p + 1) & (len(sh) - 1)
    return -1


@njit(cache=True)
def add_sort(s, h, sorts, kinds, count, sh, sid):
    p = h & (len(sh) - 1)
    while sid[p] >= 0:
        if sh[p] == h:
            return sid[p]
        p = (p + 1) & (len(sh) - 1)
    n = count[0]
    if n >= len(sorts):
        raise ValueError("too many sorts of players")
    sh[p], sid[p] = h, n
    sorts[n] = s
    kinds[n] = kind_of(s)
    if s[TWO]:
        sorts[n, ONE + Y], sorts[n, ONE + VY] = second(s, grid(s, False)[2])
    sorts[n, Y] = sorts[n, VY] = 0
    count[0] = n + 1
    return n


@njit(cache=True)
def place(s, rough):
    """Its place on the grid: the point below and left of it, and how far it is from there."""
    qy, qv, soft = grid(s, rough)
    a, b = s[Y] / qy, (s[VY] / qv if qv < 1e8 else 0.0)
    if not soft:
        return int(np.round(a)), int(np.round(b)), 0.0, 0.0
    i, j = np.floor(a + 1e-6), np.floor(b + 1e-6)
    return int(i), int(j), max(a - i, 0.0), max(b - j, 0.0)


@njit(cache=True)
def key_of(sort, i, j):
    return (np.int64(sort) << 40) | ((i + OFF) << 20) | (j + OFF)


@njit(cache=True)
def player(key, sorts, rough, e, s):
    """The player that a key stands for. e = its exact height and speed, and those of the second one, if it is not rough."""
    s[:] = sorts[key >> 40]
    if not rough:
        s[Y], s[VY] = e[0], e[1]
        if s[TWO]:
            s[ONE + Y], s[ONE + VY] = e[2], e[3]
        return
    qy, qv, _ = grid(s, rough)
    s[Y] = (((key >> 20) & 0xFFFFF) - OFF) * qy
    s[VY] = ((key & 0xFFFFF) - OFF) * qv if qv < 1e8 else 0.0


@njit(cache=True)
def danger(near, two):
    """How likely it crashes in this step, because nobody knows exactly where it is. near = room to the closest danger.
    two = there are two that fly with little room: what it knows about those is less exact."""
    if two:
        return 0.02 * np.exp(-near / 3) if near < 24 else 0.0
    return 0.04 * np.exp(-near) if near < 12 else 0.0


# ---------------------------------------------------------------- one frame
@njit(cache=True)
def frame(s, k0, boxes, lo, hi, coin, out, w):
    """All that player s can be doing one frame after step k0: out[0] with the same button, out[1 + k] with the other one
    from k steps later on. w = how likely each survives, and more with a coin."""
    a, good, was = out[0], 1.0, 1 if s[HELD] > 0 else 0
    a[:] = s
    a[COINS] = 0
    for k in range(FRAME):
        if good <= 0:
            w[k + 1] = 0
            continue
        b, g = out[k + 1], good
        b[:] = a
        for j in range(k, FRAME):
            near = step(b, (k0 + j + 1) * SPEED / HZ, 1 - was, boxes, lo, hi)
            if near <= 0:
                g = 0.0
                break
            g *= 1 - danger(near, b[TWO] > 0 and (b[MODE] == SHIP or b[MODE] == UFO))
        w[k + 1] = g
        near = step(a, (k0 + k + 1) * SPEED / HZ, was, boxes, lo, hi)
        good = good * (1 - danger(near, a[TWO] > 0 and (a[MODE] == SHIP or a[MODE] == UFO))) if near > 0 else 0.0
    w[0] = good
    for k in range(WAYS):
        if w[k] > 0:
            if out[k][COINS] > 0:
                w[k] *= (1 + coin) ** out[k][COINS]
            tidy(out[k], (k0 + FRAME) * SPEED / HZ, boxes)


@njit(parallel=True, cache=True)
def spread(keys, exact, easy, n, k0, boxes, lo, hi, coin, sorts, sh, sid, rough, next_rough, before, luck, out, w, sort, spot, rest, ease):
    """before = what was learned about the next frame the last time: where it is clear what is best there, they mostly do that."""
    old_keys, old_exact, old_good, old_kinds = before
    for i in prange(n):
        s = np.empty(NS)
        player(keys[i], sorts, rough, exact[i % len(exact)], s)
        frame(s, k0, boxes, lo, hi, coin, out[i], w[i])
        keep, change = 0.0, 0.0
        if len(old_keys):
            for k in range(WAYS):
                if w[i, k] > 0:
                    v = w[i, k] * near_ones(out[i, k], old_keys, old_exact, old_good, old_kinds)[0]
                    if k == 0:
                        keep, change = v, v * luck[FRAME]
                    else:
                        change += v * luck[k - 1]
        likely, sure = 0.12, max(keep, change)
        if sure > 0:
            likely = 1 / (1 + np.exp(min(max((keep - change) / (FIRM * sure), -50.0), 50.0)))
        for k in range(WAYS):
            if w[i, k] > 0:
                b = out[i, k]
                ease[i, k] = easy[i] * (ODDS[k] if sure <= 0 else 1 - likely + likely * luck[FRAME] if k == 0 else max(likely * luck[k - 1], 0.0005))
                sort[i, k] = find_sort(sort_of(b), sh, sid)
                spot[i, k, 0], spot[i, k, 1], rest[i, k, 0], rest[i, k, 1] = place(b, next_rough)


@njit(cache=True)
def name_new(out, w, sort, n, sorts, kinds, count, sh, sid):
    """Gives the sorts of players that were never seen before a number."""
    for i in range(n):
        for k in range(WAYS):
            if w[i, k] > 0 and sort[i, k] < 0:
                sort[i, k] = add_sort(out[i, k], sort_of(out[i, k]), sorts, kinds, count, sh, sid)


@njit(cache=True)
def note(b, y, v, e):
    """Writes down exactly where player b is: on the grid if it flies, and the second one as far down as the first one is up."""
    qy, qv, soft = grid(b, False)
    e[0], e[1] = b[Y], b[VY]
    if soft:
        e[0], e[1] = y * qy, v * qv if qv < 1e8 else 0.0
    if b[TWO]:
        e[2], e[3] = b[ONE + Y], b[ONE + VY]
        if soft:
            e[2] += b[Y] - e[0]
            e[3] += b[VY] - e[1]


@njit(parallel=True, cache=True)
def join(out, w, sort, spot, rest, ease, n, slot, when, owner, now, fresh, fresh_exact, fresh_easy, fresh_top, many):
    """Lists all points of the grid that are needed for the next frame, without any twice."""
    for p in prange(PARTS):
        m, mask = 0, slot.shape[1] - 1
        for i in range(n):
            for k in range(WAYS):
                if w[i, k] <= 0:
                    continue
                fy, fv = rest[i, k, 0], rest[i, k, 1]
                for c in range(4):
                    part = (fy if c & 1 else 1 - fy) * (fv if c & 2 else 1 - fv)
                    if part < LEAST:
                        continue
                    key = key_of(sort[i, k], spot[i, k, 0] + (c & 1), spot[i, k, 1] + (c >> 1))
                    h = mix(key)
                    if (h >> 50) & (PARTS - 1) != p:
                        continue
                    q = h & mask
                    while when[p, q] == now and slot[p, q] != key:
                        q = (q + 1) & mask
                    e = np.float32(ease[i, k] * part)
                    if when[p, q] != now:
                        if m >= fresh.shape[1]:
                            continue
                        when[p, q] = now
                        slot[p, q] = key
                        owner[p, q] = m
                        fresh[p, m] = key
                        fresh_easy[p, m], fresh_top[p, m] = 0, -1
                        m += 1
                    o = owner[p, q]
                    fresh_easy[p, o] += e
                    if e > fresh_top[p, o]:
                        fresh_top[p, o] = e
                        note(out[i, k], spot[i, k, 0] + (c & 1), spot[i, k, 1] + (c >> 1), fresh_exact[p, o])
        many[p] = m


@njit(parallel=True, cache=True)
def gather(fresh, fresh_exact, fresh_easy, many, keys, exact, easy):
    """Puts the lists of all parts behind each other. Returns how long that is, or -1 if it is too long."""
    at = np.zeros(PARTS + 1, np.int64)
    for p in range(PARTS):
        at[p + 1] = at[p] + many[p]
    if at[PARTS] > len(keys):
        return -1
    for p in prange(PARTS):
        keys[at[p]:at[p + 1]] = fresh[p, :many[p]]
        exact[at[p]:at[p + 1]] = fresh_exact[p, :many[p]]
        easy[at[p]:at[p + 1]] = fresh_easy[p, :many[p]]
    return at[PARTS]


@njit(parallel=True, cache=True)
def cells_of(keys, exact, sorts, cells):
    for i in prange(len(keys)):
        s = np.empty(NS)
        player(keys[i], sorts, False, exact[i], s)
        cells[i] = cell_of(s)


@njit(parallel=True, cache=True)
def pick(cells, easy, power, score):
    """The lower the score, the more it is worth to follow this one. easy = how often someone who knows nothing gets there:
    levels are made so that many ways lead to the same place. More are followed of the cells where that is often."""
    for p in prange(PARTS):
        mine = np.nonzero((cells >> 50) & (PARTS - 1) == p)[0]
        mine = mine[np.argsort(cells[mine])]
        a = 0
        while a < len(mine):
            h, z, often = cells[mine[a]], a, 0.0
            while z < len(mine) and cells[mine[z]] == h:
                often += easy[mine[z]]
                z += 1
            group = mine[a:z]
            group = group[np.argsort(-easy[group])]
            for r in range(len(group)):
                score[group[r]] = (r + 0.5) / max(often, 1e-12) ** power
            a = z


@njit(cache=True)
def shelf(e):
    """Where a player stands on the shelf of a frame with two players, from its exact heights."""
    return np.int64(max(e[0], 0.0) / ROOM) * 4096 + np.int64(max(e[2], 0.0) / ROOM)


@njit(parallel=True, cache=True)
def shelves(exact, out):
    for i in prange(len(exact)):
        out[i] = shelf(exact[i])


@njit(cache=True)
def near_ones(s, keys, exact, good, kinds):
    """How good those are that are most like player s, and how far off the closest one is. The list is in the order of the shelf."""
    me, two = kind_of(s), s[TWO] > 0
    wide, fast = (2.0, 0.5) if two else (0.7, 0.3)
    both = 1.0 if two and grid(s, False)[2] else 0.0    # while both fly the button cannot change their sum: so that matters more
    y, v, y2, v2 = s[Y], s[VY], s[ONE + Y] if two else 0.0, s[ONE + VY] if two else 0.0
    here = np.array([y, v, y2, v2])
    gone = 0.0 if s[MODE] == WAVE else 1.0 / fast, 0.0 if s[ONE + MODE] == WAVE or not two else 1.0 / fast
    off, what, m, close = np.empty(400), np.empty(400), 0, 1e9
    for side in range(-1, 2):
        want = shelf(here) + 4096 * side - 1
        a, z = 0, len(keys)
        while a < z:                                    # the first one that stands there
            j = (a + z) // 2
            if shelf(exact[j]) < want:
                a = j + 1
            else:
                z = j
        while a < len(keys) and shelf(exact[a]) <= want + 2:
            e = exact[a]
            d = ((e[0] - y) / wide) ** 2 + ((e[2] - y2) / wide) ** 2 + ((e[1] - v) * gone[0]) ** 2 + ((e[3] - v2) * gone[1]) ** 2
            if both:
                d = 0.4 * d + ((e[0] + e[2] - y - y2) / 2.0) ** 2 + ((e[1] + e[3] - v - v2) * gone[0] * gone[1]) ** 2
            if d < close + 20 and kinds[keys[a] >> 40] == me:
                close = min(close, d)
                if m == 400:                            # no room: forget the ones that are too far off
                    n = 0
                    for j in range(m):
                        if off[j] < close + 20 and j % 2 == 0:
                            off[n], what[n] = off[j], what[j]
                            n += 1
                    m = n
                off[m], what[m] = d, good[a]
                m += 1
            a += 1
    if m == 0 or close > FAR:
        return 0.0, 1e9
    total, much, soft = 0.0, 0.0, 0.5 / max(1.0, close / 3)     # the further off they all are, the more of them count
    for j in range(m):
        g = 1 / (1 + (off[j] - close) * soft * 0.25) ** 4       # nearly the same as exp(-...), but faster
        total += g * what[j]
        much += g
    return total / much, close


@njit(parallel=True, cache=True)
def shelve(keys, slot, when, owner, now):
    """A list to find the players of one frame quickly."""
    first, part, order = np.zeros(PARTS + 2, np.int64), np.empty(len(keys), np.int8), np.empty(len(keys), np.int32)
    for i in range(len(keys)):
        part[i] = (mix(keys[i]) >> 50) & (PARTS - 1)
        first[part[i] + 2] += 1
    for p in range(PARTS):
        first[p + 2] += first[p + 1]
    for i in range(len(keys)):                          # sorted into the parts, whatever order they come in
        order[first[part[i] + 1]] = i
        first[part[i] + 1] += 1
    for p in prange(PARTS):
        for o in range(first[p], first[p + 1]):
            i = order[o]
            q = mix(keys[i]) & (slot.shape[1] - 1)
            while when[p, q] == now:
                q = (q + 1) & (slot.shape[1] - 1)
            when[p, q] = now
            slot[p, q] = keys[i]
            owner[p, q] = i


@njit(cache=True)
def value(b, sorts, kinds, sh, sid, rough, pair, keys, exact, slot, when, owner, now, good):
    """How good it is to be player b at the start of the frame that is on the shelf, and how much of it was found there."""
    sort = find_sort(sort_of(b), sh, sid)
    if sort < 0:
        return others(b, keys, exact, good, kinds) if pair else (0.0, 0.0)
    i, j, fy, fv = place(b, rough)
    total, much = 0.0, 0.0
    for c in range(4):
        part = (fy if c & 1 else 1 - fy) * (fv if c & 2 else 1 - fv)
        if part < LEAST:
            continue
        key = key_of(sort, i + (c & 1), j + (c >> 1))
        h = mix(key)
        p, q = (h >> 50) & (PARTS - 1), h & (slot.shape[1] - 1)
        while when[p, q] == now:
            if slot[p, q] == key:
                total += part * good[owner[p, q]]
                much += part
                break
            q = (q + 1) & (slot.shape[1] - 1)
    if much > 0:
        return total / much, much
    return others(b, keys, exact, good, kinds) if pair else (0.0, 0.0)


@njit(cache=True)
def others(b, keys, exact, good, kinds):
    """The same from those that are like b, for one that was left out."""
    v, close = near_ones(b, keys, exact, good, kinds)
    return v, 1.0 if close < 1e8 else 0.0


@njit(parallel=True, cache=True)
def back(keys, exact, next_keys, next_exact, k0, boxes, lo, hi, coin, luck, sorts, kinds, sh, sid, rough, next_rough, pair, slot, when, owner, now, later, trust, V):
    """V = how good it is to be each of the players of a frame, from how good it is in the next frame."""
    for i in prange(len(keys)):
        s, out, w = np.empty(NS), np.empty((WAYS, NS)), np.empty(WAYS)
        player(keys[i], sorts, rough, exact[i % len(exact)], s)
        frame(s, k0, boxes, lo, hi, coin, out, w)
        keep, much = value(out[0], sorts, kinds, sh, sid, next_rough, pair, next_keys, next_exact, slot, when, owner, now, later) if w[0] > 0 else (0.0, 1.0)
        keep *= w[0]
        change, known_ = luck[FRAME] * keep, luck[FRAME] if much > 0 else 0.0
        for k in range(FRAME):
            good, much = value(out[k + 1], sorts, kinds, sh, sid, next_rough, pair, next_keys, next_exact, slot, when, owner, now, later) if w[k + 1] > 0 else (0.0, 1.0)
            change += luck[k] * w[k + 1] * good
            known_ += luck[k] if much > 0 else 0.0
        if trust:                                       # what was left out is probably like the others
            change = change / known_ if known_ > 0.5 else 0.0
        V[i] = max(keep, change)


class Skill:
    """What was learned about a level. In frame i the player can be keys[at[i]:at[i + 1]], and good says how good each of them is.
    exact[low[i]:] has their heights and speeds, if they are not rough."""

    def __init__(self, **parts):
        self.__dict__.update(parts)
        self.lo, self.hi = index(self.boxes, self.end + 600)
        self.table = self.at, self.keys, self.good, self.rough, self.low, self.exact, self.sorts, self.sh, self.sid, self.pairs, self.kinds

    def save(self, folder):
        """Every part gets a file of its own. So several programs can read them at once, and share the memory for it."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in PIECES:
            np.save(folder / f"{name}.npy", getattr(self, name))

    @classmethod
    def load(cls, folder):
        parts = {name: np.load(Path(folder) / f"{name}.npy", mmap_mode="c") for name in PIECES}
        for name, v in parts.items():
            parts[name] = v.item() if v.ndim == 0 else np.asarray(v)
        return cls(**parts)


PIECES = ("at", "keys", "good", "rough", "low", "exact", "sorts", "sh", "sid", "pairs", "kinds", "boxes", "end", "start", "frames", "reached", "chance", "coin")


@njit(parallel=True, cache=True)
def in_order(at, keys, good, rough, low, exact, pairs):
    """Sorts the players of every frame by their key, to find them later. Two players are in the order of the shelf already."""
    for i in prange(len(at) - 1):
        a, b = at[i], at[i + 1]
        if pairs[i]:
            continue
        o = np.argsort(keys[a:b])
        keys[a:b], good[a:b] = keys[a:b][o], good[a:b][o]
        if not rough[i]:
            c = low[i]
            exact[c:c + b - a] = exact[c:c + b - a][o]


def learn(boxes, end, coin=0.1, luck=LUCK, start=None, cap=CAP, rounds=ROUNDS, show=False):
    """boxes in time units (see speed.py), end in the same. coin = how much better it is to finish with one more coin.

    Two players can be doing far too much to follow it all. So where there are two, it goes through the level several times.
    The first time they survive a bit more than they should, and it follows some of everything. After that it follows what
    happens when it does what seemed best the last time, with all the mistakes that can happen on the way."""
    start = start_state() if start is None else start
    if not ((boxes[:, 0] == PORTAL) & (boxes[:, 5] == 50)).any():
        return once(boxes, end, coin, luck, start, cap)
    s = start.copy()
    s[GRACE] = GENTLE
    skill = once(boxes, end, coin, luck, s, cap)
    skill.start[GRACE] = 0
    for r in range(rounds):
        if show:
            far, _, _ = test(skill, 400)
            print(f"   round {r}: value {skill.chance:.3f}, {100 * (far == 0).mean():.1f}% of 400 tries get there", flush=True)
        skill = once(boxes, end, coin, luck, start, cap, skill)
    return skill


def once(boxes, end, coin, luck, start, cap, first=None):
    """Goes through the level once. first = what it learned the last time."""
    lo, hi = index(boxes, end + 600)
    s = start.copy()
    for k in range(BASE):
        step(s, (k + 1) * SPEED / HZ, 0, boxes, lo, hi)
    tidy(s, BASE * SPEED / HZ, boxes)
    both = boxes[(boxes[:, 0] == PORTAL) & (boxes[:, 5] >= 50)]         # where a second player comes and goes
    both = np.array([(a[1] - 60, min([b[3] for b in both if b[5] == 51 and b[1] > a[1]], default=end) + 60) for a in both if a[5] == 50]).reshape(-1, 2)
    wide, bases = (4, 64 * BASES) if len(both) else (2, BASES)
    sorts, count = np.zeros((bases // 2, NS), np.float32), np.zeros(1, np.int64)
    kinds, sh, sid = np.zeros(bases // 2, np.int64), np.zeros(bases, np.int64), np.full(bases, -1, np.int32)
    i, j, _, _ = place(s, False)
    keys = [np.array([key_of(add_sort(s, sort_of(s), sorts, kinds, count, sh, sid), i, j)], np.int64)]
    exact, nothing = [np.array([[s[Y], s[VY], 0, 0][:wide]], np.float32)], np.zeros((1, wide), np.float32)
    size, w, rough, pairs = 1024, None, [False], [False]
    slots, most = (4 * SLOTS, max(2 * cap, 30 * PAIRS)) if len(both) else (SLOTS, 2 * cap)
    slot, when, owner = np.zeros((PARTS, slots), np.int64), np.zeros((PARTS, slots), np.int32), np.zeros((PARTS, slots), np.int32)
    fresh, many, room, now = np.zeros((PARTS, slots // 2), np.int64), np.zeros(PARTS, np.int64), np.zeros(most, np.int64), 0
    fresh_exact, room_exact = np.zeros((PARTS, slots // 2, wide), np.float32), np.zeros((most, wide), np.float32)
    fresh_easy, room_easy, easy = np.zeros((PARTS, slots // 2), np.float32), np.zeros(most, np.float32), np.ones(1, np.float32)
    fresh_top = np.zeros((PARTS, slots // 2), np.float32)
    cells, score = np.zeros(most if len(both) else 0, np.int64), np.zeros(most if len(both) else 0, np.float32)
    nobody = np.zeros(0, np.int64), np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    frames = int(np.ceil(end / SPEED * HZ / FRAME))
    for i in range(frames):
        n = len(keys[-1])
        if w is None or n > len(w):
            while size < n:
                size *= 2
            out, w = np.zeros((size, WAYS, NS)), np.zeros((size, WAYS))
            sort, spot, rest = np.zeros((size, WAYS), np.int32), np.zeros((size, WAYS, 2), np.int64), np.zeros((size, WAYS, 2))
            ease = np.zeros((size, WAYS), np.float32)
        x = (FRAME * (i + 1) + BASE) * SPEED / HZ
        pair = ((both[:, 0] < x) & (x < both[:, 1])).any()
        rough.append(n > MANY and not pair)
        pairs.append(bool(pair))
        before = nobody
        if first and i + 2 < len(first.at) and first.pairs[i + 1]:
            a, b, c = first.at[i + 1], first.at[i + 2], first.low[i + 1]
            before = first.keys[a:b], first.exact[c:c + b - a], first.good[a:b], first.kinds
        spread(keys[-1], exact[-1], easy, n, FRAME * i + BASE, boxes, lo, hi, coin, sorts, sh, sid, rough[i], rough[i + 1], before, luck, out, w, sort, spot, rest, ease)
        name_new(out, w, sort, n, sorts, kinds, count, sh, sid)
        now += 1
        join(out, w, sort, spot, rest, ease, n, slot, when, owner, now, fresh, fresh_exact, fresh_easy, fresh_top, many)
        m = gather(fresh, fresh_exact, fresh_easy, many, room, room_exact, room_easy)
        if m == 0:
            break
        kept, most = slice(0, m), PAIRS if pair else cap
        if m < 0 or m > most and not pair:
            raise ValueError(f"more than {cap} different players in frame {i}")
        if m > most:
            if first:
                score[:m] = -room_easy[:m]                  # the ones that are the most likely
            else:
                cells_of(room[:m], room_exact, sorts, cells)
                pick(cells[:m], room_easy, POWER, score)
            kept = np.argpartition(score[:m], most)[:most]
        if pair:
            if m <= most:
                kept = np.arange(m)
            shelves(room_exact[kept], cells)
            kept = kept[np.argsort(cells[:len(kept)], kind="stable")]
        keys.append(room[kept].copy())
        exact.append(nothing if rough[i + 1] else room_exact[kept].copy())
        easy = room_easy[kept] / room_easy[kept].sum()
    # from the last frame that anyone reached back to the start
    good, scale = [np.ones(len(keys[-1]), np.float32)], 0.0
    for i in range(len(keys) - 2, -1, -1):
        now += 1
        shelve(keys[i + 1], slot, when, owner, now)
        V = np.zeros(len(keys[i]), np.float32)
        back(keys[i], exact[i], keys[i + 1], exact[i + 1], FRAME * i + BASE, boxes, lo, hi, coin, luck, sorts, kinds, sh, sid,
             rough[i], rough[i + 1], pairs[i + 1], slot, when, owner, now, good[-1], first is None, V)
        top = float(V.max())
        if os.environ.get("GD_SHOW") and (i % 20 == 0 or i > len(keys) - 24):
            print("   frame", i, "x", round((FRAME * i + BASE) * SPEED / HZ), "players", len(V), "next", len(keys[i + 1]), "pair", pairs[i + 1], "best", round(top, 5), "scale", round(scale, 2), "alive", round(float((V > 0).mean()), 3), flush=True)
        if 0 < top < 1e-3:                              # only comparing matters, so it may not become too small
            V /= top
            scale += np.log(top)
        good.append(V)
    good.reverse()
    chance, rough = float(good[0][0]) * np.exp(scale), np.array(rough[:len(keys)])
    at, low = np.r_[0, np.cumsum([len(g) for g in good])], np.r_[0, np.cumsum([len(e) for e in exact])]
    keys, good, exact = np.concatenate(keys), np.concatenate(good), np.concatenate(exact)
    pairs, sorts = np.array(pairs[:len(at) - 1]), sorts[:count[0]].copy()
    in_order(at, keys, good, rough, low, exact, pairs)
    done = Skill(at=at, keys=keys, good=good, rough=rough, low=low, exact=exact, sorts=sorts, sh=sh, sid=sid, pairs=pairs, kinds=kinds[:count[0]].copy(),
                 boxes=boxes, end=end, start=s, frames=len(rough) - 1, reached=(len(rough) - 1) * FRAME * SPEED / HZ, chance=chance, coin=coin)
    return done


# ---------------------------------------------------------------- playing by what was learned
@njit(cache=True)
def known(b, i, table):
    """How good it is to be player b in frame i, and how much of it was found."""
    at, keys, good, rough, _, _, _, sh, sid, pairs, _ = table
    sort = -1 if pairs[i] else find_sort(sort_of(b), sh, sid)
    if sort < 0:
        return 0.0, 0.0
    i0, i1 = at[i], at[i + 1]
    y, v, fy, fv = place(b, rough[i])
    total, much = 0.0, 0.0
    for c in range(4):
        part = (fy if c & 1 else 1 - fy) * (fv if c & 2 else 1 - fv)
        if part < LEAST:
            continue
        key = key_of(sort, y + (c & 1), v + (c >> 1))
        q = i0 + np.searchsorted(keys[i0:i1], key)
        if q < i1 and keys[q] == key:
            total += part * good[q]
            much += part
    return (total / much if much > 0 else 0.0), much


@njit(cache=True)
def like(s, i, table):
    """How good it is to be player s in frame i, from the players that are most like it, and how far off the closest of them is."""
    at, keys, good, rough, low, exact, sorts, _, _, pairs, kinds = table
    me, one, q, i1 = kind_of(s), np.empty(NS), at[i], at[i + 1]
    qy, _, _ = grid(s, rough[i])
    total, much, close = 0.0, 1e-300, 1e9
    if pairs[i]:                                        # here almost every one is a sort of its own
        return near_ones(s, keys[q:i1], exact[low[i]:low[i] + i1 - q], good[q:i1], kinds)
    while q < i1:
        sort = keys[q] >> 40
        last = q + np.searchsorted(keys[q:i1], (sort + 1) << 40)
        if kinds[sort] == me:
            a = q + np.searchsorted(keys[q:last], key_of(sort, int((s[Y] - 6) / qy), -OFF))
            z = q + np.searchsorted(keys[q:last], key_of(sort, int((s[Y] + 6) / qy) + 1, -OFF))
            for j in range(a, z):
                e = low[i] + (0 if rough[i] else j - at[i])
                player(keys[j], sorts, rough[i], exact[e], one)
                d = ((one[Y] - s[Y]) / 0.7) ** 2 + (0.0 if s[MODE] == WAVE else ((one[VY] - s[VY]) / 0.3) ** 2)
                close = min(close, d)
                if d < 1000:
                    g = np.exp(-0.5 * d)
                    total += g * good[j]
                    much += g
        q = last
    return total / much, close


@njit(cache=True)
def judge(b, i, table, boxes, lo, hi, coin):
    """How good it is to be player b at the start of frame i. If there never was one like it, it looks what becomes of it
    with the same button, until there is. If that goes wrong, the one that was most like it has to do. That changes b."""
    sure, nearest, guess = 1.0, FAR, 0.0
    for j in range(i, min(i + 40, len(table[0]) - 1)):
        v, much = known(b, j, table)
        if much > 0.5:
            return sure * v
        v, close = like(b, j, table)
        if close < (FAR if table[9][j] else 6):         # two players are never exactly like one that it knows
            return sure * v
        if close < nearest:
            nearest, guess = close, 0.8 * sure * v
        for k in range(FRAME):
            x = (FRAME * j + BASE + k + 1) * SPEED / HZ
            near = step(b, x, 1 if b[HELD] > 0 else 0, boxes, lo, hi)
            if near <= 0:
                return guess
            sure *= 1 - danger(near, b[TWO] > 0 and (b[MODE] == SHIP or b[MODE] == UFO))
        sure *= (1 + coin) ** b[COINS]
        tidy(b, x, boxes)
    return sure if i + 40 >= len(table[0]) - 1 else guess


@njit(cache=True)
def choose(s, i, table, boxes, lo, hi, coin, luck):
    """How good it is for player s in frame i to keep the button and to change it."""
    out, w = np.empty((WAYS, NS)), np.empty(WAYS)
    frame(s, FRAME * i + BASE, boxes, lo, hi, coin, out, w)
    for k in range(WAYS):
        if w[k] > 0:
            w[k] *= judge(out[k], i + 1, table, boxes, lo, hi, coin)
    change = luck[FRAME] * w[0]
    for k in range(FRAME):
        change += luck[k] * w[k + 1]
    return w[0], change


@njit(parallel=True, cache=True)
def practise(start, frames, table, boxes, lo, hi, coin, luck, tries, jitter, late, off, seed, track):
    """Plays a level many times. jitter = how many steps a press is early or late, typically; late = how often it comes
    a whole frame late; off = units that it sees the player too high or too low. track = room for everything about the
    paths, or for nothing. Returns where each try died (0 = it did not) and its coins."""
    far, got = np.zeros(tries), np.zeros(tries, np.int64)
    for t in prange(tries):
        np.random.seed(seed + 7919 * t)
        s, always = start.copy(), np.random.normal(0, jitter / 2)
        for i in range(frames):
            if t < len(track):
                track[t, i] = s
            q = s.copy()
            for o in range(0, TWO if s[TWO] else ONE, ONE):
                if not s[o + GROUND]:                   # where it seems to be
                    q[o + Y] += np.random.normal(0, off)
                    if s[o + MODE] != WAVE:
                        q[o + VY] += np.random.normal(0, off / 4)
            keep, change = choose(q, i, table, boxes, lo, hi, coin, luck)
            turn = FRAME
            if change > keep:
                turn = max(int(np.round(AIM + always + np.random.normal(0, jitter))), 0)
                if np.random.random() < late:
                    turn = FRAME
            was = 1 if s[HELD] > 0 else 0
            for k in range(FRAME):
                x = (FRAME * i + BASE + k + 1) * SPEED / HZ
                if step(s, x, was if k < turn else 1 - was, boxes, lo, hi) <= 0:
                    far[t] = x
                    break
            if far[t] > 0:
                break
        got[t] = int(s[COINS])
    return far, got


def test(skill, tries=400, jitter=0.7, late=0.02, off=0.6, seed=0, luck=LUCK, watch=0):
    """Returns where each try died (0 = it did not), its coins, and everything about the first ones, as many as watch."""
    track = np.zeros((watch, skill.frames if watch else 0, NS), np.float32)
    far, got = practise(skill.start, skill.frames, skill.table, skill.boxes, skill.lo, skill.hi, skill.coin, luck, tries, jitter, late, off, seed, track)
    return far, got, track


def load(number):
    """A level's map in time units, where it ends, and its clock."""
    L = Level(number, whole=True)
    clock = Clock(L.boxes)
    return clock.boxes(L.boxes), float(clock.to_u(L.end - 340)), clock


def step_back():
    """Everything else on this PC goes first."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)


if __name__ == "__main__":
    step_back()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("levels", type=int, nargs="+")
    a.add_argument("--coin", type=float, default=0.1)
    a.add_argument("--tries", type=int, default=400)
    a.add_argument("--save", action="store_true", help="keep what it learned, for pilot.py")
    a = a.parse_args()
    for n in a.levels:
        boxes, end, clock = load(n)
        t = time.time()
        skill = learn(boxes, end, a.coin)
        t1 = time.time()
        size = np.diff(skill.at)
        print(f"level {n}: {'whole way' if skill.reached >= end - 1 else 'STUCK'} at {100 * skill.reached / end:.0f}% (x={float(clock.to_x(skill.reached)):.0f}), "
              f"learned in {t1 - t:.1f} s, {size.mean():.0f} different players at a time, most {size.max()}, {size.sum() / 1e6:.1f} million, value {skill.chance:.3f}", flush=True)
        if a.save:
            skill.save(SKILLS / str(n))
        far, got, _ = test(skill, a.tries)
        done = far == 0
        spots, counts = np.unique(np.round(clock.to_x(far[~done]) / 50) * 50, return_counts=True)
        print(f"   {100 * done.mean():.0f}% of {a.tries} tries get there, coins {np.bincount(got[done], minlength=4).tolist()}, "
              f"crashes (count, x) {sorted(zip(counts.tolist(), spots.astype(int).tolist()), reverse=True)[:6]}, {time.time() - t1:.1f} s", flush=True)
