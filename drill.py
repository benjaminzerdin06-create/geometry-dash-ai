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
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from levels import Level
from sim import (BALL, CEIL, COINS, CUBE, FIRED, FLIP, FLOOR, FRAME, FRESH, GROUND, HELD, HZ, LAST, MODE, NS, RATE, SINCE, SMALL, SPEED,
                 SPREAD, USED, VY, WAS1, WAS2, WAVE, Y, index, start_state, step)
from speed import Clock

HERE = Path(__file__).parent
SKILLS = HERE / "data" / "skills"
AIM = 2                         # a new button should work this many steps after the start of a frame
BASE = SPREAD - AIM             # frame i begins at step FRAME * i + BASE: then its button is press[i] everywhere else too
LUCK = np.array([0.04, 0.14, 0.60, 0.14, 0.08])     # how likely it works after 0, 1, 2, 3 steps, or not in this frame at all
WAYS = FRAME + 1                # the same button, or the other one after 0, 1, 2 or 3 steps
CAP = 200000                    # different things that the player can be doing at one moment, at most
MANY = 6000                     # from so many on, what jumps is not followed exactly any more
PARTS = 16                      # the work of joining them is split in so many parts
SLOTS = 1 << 15                 # places in the list of each part
BASES = 1 << 16
LEAST = 0.02                    # a point of the grid that counts for less than this is left out
OFF = 1 << 19


# ---------------------------------------------------------------- what counts as the same
@njit(cache=True)
def grid(mode, rough):
    """How far apart the points of the grid are in height and speed, and whether it mixes them."""
    if mode == WAVE:
        return 1.0, 1e9, True
    if (mode == CUBE or mode == BALL) and not rough:
        return 0.1, 0.05, False
    return 2.0, 0.4, True


@njit(cache=True)
def tidy(s, x, boxes):
    """Forgets what cannot matter any more, so that more players count as the same."""
    for c in (USED, WAS1, WAS2, LAST):
        u = int(s[c])
        if u >= 0 and boxes[u, 3] < x - 40:
            s[c] = -1
    s[SINCE] = s[FIRED] = 99
    s[COINS] = 0


@njit(cache=True)
def kind_of(s):
    """What the player is, apart from its height and speed, as one number."""
    return int(s[MODE] + 8 * s[FLIP] + 16 * s[GROUND] + 32 * s[HELD] + 64 * s[FRESH] + 128 * s[SMALL] + 256 * np.floor(s[FLOOR] / 30))


@njit(cache=True)
def mix(h):
    h = (h ^ (h >> 31)) * -7046029254386353131
    h = (h ^ (h >> 29)) * -4417276706812531889
    return h ^ (h >> 32)


@njit(cache=True)
def sort_of(s):
    """Like kind_of, with what it used last, and the ceiling and the speed of the level."""
    h = np.int64(kind_of(s)) * 1000003 + mix(np.int64(s[USED])) + mix(np.int64(s[WAS1])) + mix(np.int64(s[WAS2]))
    h = (h * 1000003 + np.int64(s[LAST])) * 1000003 + np.int64(min(s[CEIL], 1e6))
    return mix(h * 1000003 + np.int64(np.round(s[RATE] * 1000)))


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
def add_sort(s, h, sorts, count, sh, sid):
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
    sorts[n, Y] = sorts[n, VY] = 0
    count[0] = n + 1
    return n


@njit(cache=True)
def place(s, rough):
    """Its place on the grid: the point below and left of it, and how far it is from there."""
    qy, qv, soft = grid(int(s[MODE]), rough)
    a, b = s[Y] / qy, (s[VY] / qv if qv < 1e8 else 0.0)
    if not soft:
        return int(np.round(a)), int(np.round(b)), 0.0, 0.0
    i, j = np.floor(a + 1e-6), np.floor(b + 1e-6)
    return int(i), int(j), max(a - i, 0.0), max(b - j, 0.0)


@njit(cache=True)
def key_of(sort, i, j):
    return (np.int64(sort) << 40) | ((i + OFF) << 20) | (j + OFF)


@njit(cache=True)
def player(key, sorts, rough, y, v, s):
    """The player that a key stands for. y and v = its exact height and speed, if it is not rough."""
    s[:] = sorts[key >> 40]
    if not rough:
        s[Y], s[VY] = y, v
        return
    qy, qv, _ = grid(int(s[MODE]), rough)
    s[Y] = (((key >> 20) & 0xFFFFF) - OFF) * qy
    s[VY] = ((key & 0xFFFFF) - OFF) * qv if qv < 1e8 else 0.0


@njit(cache=True)
def danger(near):
    """How likely it crashes in this step, because nobody knows exactly where it is. near = room to the closest danger."""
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
            g *= 1 - danger(near)
        w[k + 1] = g
        near = step(a, (k0 + k + 1) * SPEED / HZ, was, boxes, lo, hi)
        good = good * (1 - danger(near)) if near > 0 else 0.0
    w[0] = good
    for k in range(WAYS):
        if w[k] > 0:
            if out[k][COINS] > 0:
                w[k] *= (1 + coin) ** out[k][COINS]
            tidy(out[k], (k0 + FRAME) * SPEED / HZ, boxes)


@njit(parallel=True, cache=True)
def spread(keys, exact, n, k0, boxes, lo, hi, coin, sorts, sh, sid, rough, next_rough, out, w, sort, spot, rest):
    for i in prange(n):
        s = np.empty(NS)
        player(keys[i], sorts, rough, exact[i % len(exact), 0], exact[i % len(exact), 1], s)
        frame(s, k0, boxes, lo, hi, coin, out[i], w[i])
        for k in range(WAYS):
            if w[i, k] > 0:
                b = out[i, k]
                sort[i, k] = find_sort(sort_of(b), sh, sid)
                spot[i, k, 0], spot[i, k, 1], rest[i, k, 0], rest[i, k, 1] = place(b, next_rough)


@njit(cache=True)
def name_new(out, w, sort, n, sorts, count, sh, sid):
    """Gives the sorts of players that were never seen before a number."""
    for i in range(n):
        for k in range(WAYS):
            if w[i, k] > 0 and sort[i, k] < 0:
                sort[i, k] = add_sort(out[i, k], sort_of(out[i, k]), sorts, count, sh, sid)


@njit(parallel=True, cache=True)
def join(out, w, sort, spot, rest, n, slot, when, now, fresh, fresh_exact, many):
    """Lists all points of the grid that are needed for the next frame, without any twice."""
    for p in prange(PARTS):
        m, mask = 0, SLOTS - 1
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
                    if when[p, q] != now:
                        if m >= fresh.shape[1]:
                            continue
                        when[p, q] = now
                        slot[p, q] = key
                        fresh[p, m] = key
                        qy, qv, soft = grid(int(out[i, k, MODE]), False)
                        if soft:
                            fresh_exact[p, m, 0] = (spot[i, k, 0] + (c & 1)) * qy
                            fresh_exact[p, m, 1] = (spot[i, k, 1] + (c >> 1)) * qv if qv < 1e8 else 0.0
                        else:
                            fresh_exact[p, m, 0], fresh_exact[p, m, 1] = out[i, k, Y], out[i, k, VY]
                        m += 1
        many[p] = m


@njit(parallel=True, cache=True)
def gather(fresh, fresh_exact, many, keys, exact):
    """Puts the lists of all parts behind each other. Returns how long that is, or -1 if it is too long."""
    at = np.zeros(PARTS + 1, np.int64)
    for p in range(PARTS):
        at[p + 1] = at[p] + many[p]
    if at[PARTS] > len(keys):
        return -1
    for p in prange(PARTS):
        keys[at[p]:at[p + 1]] = fresh[p, :many[p]]
        exact[at[p]:at[p + 1]] = fresh_exact[p, :many[p]]
    return at[PARTS]


@njit(parallel=True, cache=True)
def shelve(keys, slot, when, owner, now):
    """A list to find the players of one frame quickly. They are already sorted into their parts."""
    first = np.zeros(PARTS + 1, np.int64)
    for i in range(len(keys)):
        first[((mix(keys[i]) >> 50) & (PARTS - 1)) + 1] += 1
    for p in range(PARTS):
        first[p + 1] += first[p]
    for p in prange(PARTS):
        for i in range(first[p], first[p + 1]):
            q = mix(keys[i]) & (SLOTS - 1)
            while when[p, q] == now:
                q = (q + 1) & (SLOTS - 1)
            when[p, q] = now
            slot[p, q] = keys[i]
            owner[p, q] = i


@njit(cache=True)
def value(b, sorts, sh, sid, rough, slot, when, owner, now, good):
    """How good it is to be player b at the start of the frame that is on the shelf, and how much of it was found there."""
    sort = find_sort(sort_of(b), sh, sid)
    if sort < 0:
        return 0.0, 0.0
    i, j, fy, fv = place(b, rough)
    total, much = 0.0, 0.0
    for c in range(4):
        part = (fy if c & 1 else 1 - fy) * (fv if c & 2 else 1 - fv)
        if part < LEAST:
            continue
        key = key_of(sort, i + (c & 1), j + (c >> 1))
        h = mix(key)
        p, q = (h >> 50) & (PARTS - 1), h & (SLOTS - 1)
        while when[p, q] == now:
            if slot[p, q] == key:
                total += part * good[owner[p, q]]
                much += part
                break
            q = (q + 1) & (SLOTS - 1)
    return (total / much if much > 0 else 0.0), much


@njit(parallel=True, cache=True)
def back(keys, exact, k0, boxes, lo, hi, coin, luck, sorts, sh, sid, rough, next_rough, slot, when, owner, now, later, V):
    """V = how good it is to be each of the players of a frame, from how good it is in the next frame."""
    for i in prange(len(keys)):
        s, out, w = np.empty(NS), np.empty((WAYS, NS)), np.empty(WAYS)
        player(keys[i], sorts, rough, exact[i % len(exact), 0], exact[i % len(exact), 1], s)
        frame(s, k0, boxes, lo, hi, coin, out, w)
        keep = w[0] * value(out[0], sorts, sh, sid, next_rough, slot, when, owner, now, later)[0] if w[0] > 0 else 0.0
        change = luck[FRAME] * keep
        for k in range(FRAME):
            if w[k + 1] > 0:
                change += luck[k] * w[k + 1] * value(out[k + 1], sorts, sh, sid, next_rough, slot, when, owner, now, later)[0]
        V[i] = max(keep, change)


class Skill:
    """What was learned about a level. In frame i the player can be keys[at[i]:at[i + 1]], and good says how good each of them is.
    exact[low[i]:] has their heights and speeds, if they are not rough."""

    def __init__(self, **parts):
        self.__dict__.update(parts)
        self.lo, self.hi = index(self.boxes, self.end + 600)
        self.table = self.at, self.keys, self.good, self.rough, self.low, self.exact, self.sorts, self.sh, self.sid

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


PIECES = ("at", "keys", "good", "rough", "low", "exact", "sorts", "sh", "sid", "boxes", "end", "start", "frames", "reached", "chance", "coin")


@njit(parallel=True, cache=True)
def in_order(at, keys, good, rough, low, exact):
    """Sorts the players of every frame by their key, to find them later."""
    for i in prange(len(at) - 1):
        a, b = at[i], at[i + 1]
        o = np.argsort(keys[a:b])
        keys[a:b], good[a:b] = keys[a:b][o], good[a:b][o]
        if not rough[i]:
            c = low[i]
            exact[c:c + b - a] = exact[c:c + b - a][o]


def learn(boxes, end, coin=0.1, luck=LUCK, start=None, cap=CAP):
    """boxes in time units (see speed.py), end in the same. coin = how much better it is to finish with one more coin."""
    lo, hi = index(boxes, end + 600)
    s = start_state() if start is None else start.copy()
    for k in range(BASE):
        step(s, (k + 1) * SPEED / HZ, 0, boxes, lo, hi)
    tidy(s, BASE * SPEED / HZ, boxes)
    sorts, count = np.zeros((BASES // 2, NS)), np.zeros(1, np.int64)
    sh, sid = np.zeros(BASES, np.int64), np.full(BASES, -1, np.int32)
    i, j, _, _ = place(s, False)
    keys = [np.array([key_of(add_sort(s, sort_of(s), sorts, count, sh, sid), i, j)], np.int64)]
    exact, nothing = [np.array([[s[Y], s[VY]]], np.float32)], np.zeros((1, 2), np.float32)
    size, w, rough = 1024, None, [False]
    slot, when, owner = np.zeros((PARTS, SLOTS), np.int64), np.zeros((PARTS, SLOTS), np.int32), np.zeros((PARTS, SLOTS), np.int32)
    fresh, many, room, now = np.zeros((PARTS, SLOTS // 2), np.int64), np.zeros(PARTS, np.int64), np.zeros(cap, np.int64), 0
    fresh_exact, room_exact = np.zeros((PARTS, SLOTS // 2, 2), np.float32), np.zeros((cap, 2), np.float32)
    frames = int(np.ceil(end / SPEED * HZ / FRAME))
    for i in range(frames):
        n = len(keys[-1])
        if w is None or n > len(w):
            while size < n:
                size *= 2
            out, w = np.zeros((size, WAYS, NS)), np.zeros((size, WAYS))
            sort, spot, rest = np.zeros((size, WAYS), np.int32), np.zeros((size, WAYS, 2), np.int64), np.zeros((size, WAYS, 2))
        rough.append(n > MANY)
        spread(keys[-1], exact[-1], n, FRAME * i + BASE, boxes, lo, hi, coin, sorts, sh, sid, rough[i], rough[i + 1], out, w, sort, spot, rest)
        name_new(out, w, sort, n, sorts, count, sh, sid)
        now += 1
        join(out, w, sort, spot, rest, n, slot, when, now, fresh, fresh_exact, many)
        m = gather(fresh, fresh_exact, many, room, room_exact)
        if m < 0:
            raise ValueError(f"more than {cap} different players in frame {i}")
        if m == 0:
            break
        keys.append(room[:m].copy())
        exact.append(nothing if rough[i + 1] else room_exact[:m].copy())
    # from the last frame that anyone reached back to the start
    good, scale = [np.ones(len(keys[-1]), np.float32)], 0.0
    for i in range(len(keys) - 2, -1, -1):
        now += 1
        shelve(keys[i + 1], slot, when, owner, now)
        V = np.zeros(len(keys[i]), np.float32)
        back(keys[i], exact[i], FRAME * i + BASE, boxes, lo, hi, coin, luck, sorts, sh, sid, rough[i], rough[i + 1], slot, when, owner, now, good[-1], V)
        top = float(V.max())
        if 0 < top < 1e-3:                              # only comparing matters, so it may not become too small
            V /= top
            scale += np.log(top)
        good.append(V)
    good.reverse()
    chance, rough = float(good[0][0]) * np.exp(scale), np.array(rough[:len(keys)])
    at, low = np.r_[0, np.cumsum([len(g) for g in good])], np.r_[0, np.cumsum([len(e) for e in exact])]
    keys, good, exact = np.concatenate(keys), np.concatenate(good), np.concatenate(exact)
    in_order(at, keys, good, rough, low, exact)
    return Skill(at=at, keys=keys, good=good, rough=rough, low=low, exact=exact, sorts=sorts[:count[0]].copy(), sh=sh, sid=sid, boxes=boxes, end=end,
                 start=s, frames=len(rough) - 1, reached=(len(rough) - 1) * FRAME * SPEED / HZ, chance=chance, coin=coin)


# ---------------------------------------------------------------- playing by what was learned
@njit(cache=True)
def known(b, i, table):
    """How good it is to be player b in frame i, and how much of it was found."""
    at, keys, good, rough, _, _, _, sh, sid = table
    sort = find_sort(sort_of(b), sh, sid)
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
    at, keys, good, rough, low, exact, sorts, _, _ = table
    me, one, q, i1 = kind_of(s), np.empty(NS), at[i], at[i + 1]
    qy, _, _ = grid(int(s[MODE]), rough[i])
    total, much, close = 0.0, 1e-300, 1e9
    while q < i1:
        sort = keys[q] >> 40
        last = q + np.searchsorted(keys[q:i1], (sort + 1) << 40)
        if kind_of(sorts[sort]) == me:
            a = q + np.searchsorted(keys[q:last], key_of(sort, int((s[Y] - 6) / qy), -OFF))
            z = q + np.searchsorted(keys[q:last], key_of(sort, int((s[Y] + 6) / qy) + 1, -OFF))
            for j in range(a, z):
                e = low[i] + (0 if rough[i] else j - at[i])
                player(keys[j], sorts, rough[i], exact[e, 0], exact[e, 1], one)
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
    with the same button, until there is. That changes b."""
    sure = 1.0
    for j in range(i, min(i + 40, len(table[0]) - 1)):
        v, much = known(b, j, table)
        if much > 0.5:
            return sure * v
        v, close = like(b, j, table)
        if close < 6:
            return sure * v
        for k in range(FRAME):
            x = (FRAME * j + BASE + k + 1) * SPEED / HZ
            near = step(b, x, 1 if b[HELD] > 0 else 0, boxes, lo, hi)
            if near <= 0:
                return 0.0
            sure *= 1 - danger(near)
        sure *= (1 + coin) ** b[COINS]
        tidy(b, x, boxes)
    return sure if i + 40 >= len(table[0]) - 1 else 0.0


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
            if not s[GROUND]:                           # where it seems to be
                q[Y] += np.random.normal(0, off)
                if s[MODE] != WAVE:
                    q[VY] += np.random.normal(0, off / 4)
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
    L = Level(number)
    clock = Clock(L.boxes)
    return clock.boxes(L.boxes), float(clock.to_u(L.end - 340)), clock


if __name__ == "__main__":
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
