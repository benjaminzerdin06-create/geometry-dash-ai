"""Plays a part of a level whose map is known, as the wave, with every press exactly on time.

The plan (see data/grief/steer2.py) says which button is best for every step and height. This program
finds out where the player really is from its height on the screen, and when the game feels a press.
It aims at the middle of a step of the game's clock, 1/240 s, so that a small delay changes nothing.

    python precise.py PLAN.npz [--tries 20] [--seed 0] [--noise 0.5] [--out flights.npz]

PLAN.npz: room (steps x heights), cost (steps x heights x buttons), xs, rise, start and the walls.
It plays against a pretend game in a process of its own, which checks the walls themselves, not the table.
"""
import argparse
import ctypes
import multiprocessing as mp
import time
from multiprocessing import shared_memory

import numba
import numpy as np

HZ = 240
Q = 8                       # heights per unit in the tables
EVENTS, SIGHTS = 4096, 1024
AHEAD = 4                   # steps between a decision and its press
STOP, KEYS, SEEN, ALIVE, ATTEMPT, READY, AT, BEGAN = range(8)


class Board:
    """What both programs share: keys with their times, and what the screen showed when."""

    def __init__(self, name=None):
        parts = [("n", (16,)), ("keys", (EVENTS, 2)), ("sights", (SIGHTS, 2))]
        size = sum(int(np.prod(s)) * 8 for _, s in parts)
        self.mem = shared_memory.SharedMemory(name, create=name is None, size=size)
        self.name, at = self.mem.name, 0
        for k, shape in parts:
            setattr(self, k, np.ndarray(shape, np.float64, self.mem.buf, at))
            at += int(np.prod(shape)) * 8
        if name is None:
            self.n[:], self.keys[:], self.sights[:] = 0, 0, 0


# ---------------------------------------------------------------- the pretend game
@numba.njit
def touch(T, M, which, ways, k, x, y, half):
    """Does the player's square touch a wall at step k?"""
    for i in range(len(M)):
        dx, dy = ways[which[i], k]
        m = M[i]
        px, py = T[i, :m, 0] + dx, T[i, :m, 1] + dy
        if px.min() > x + half or px.max() < x - half or py.min() > y + half or py.max() < y - half:
            continue
        cx, cy, apart = px.mean(), py.mean(), False
        for a in range(m):
            b = (a + 1) % m
            nx, ny = py[b] - py[a], px[a] - px[b]
            if abs(nx) + abs(ny) < 1e-6:
                continue
            if nx * (px[a] - cx) + ny * (py[a] - cy) < 0:
                nx, ny = -nx, -ny
            if nx * (x - px[a]) + ny * (y - py[a]) > half * (abs(nx) + abs(ny)):
                apart = True
                break
        if not apart:
            return True
    return False


def game(name, plan, seed, noise, rate, out):
    """Attempt after attempt. A key is felt after a delay that is different in every session."""
    b, f, rng = Board(name), np.load(plan), np.random.default_rng(seed)
    n, xs, rise, half = b.n, f["xs"], f["rise"], f["half"]
    T, M, which, ways = f["T"], f["M"], f["which"], f["ways"]
    touch(T, M, which, ways, 0, 0.0, 30.0, 3.0)
    felt, shown = rng.uniform(0.006, 0.016), rng.uniform(0.004, 0.012)      # delay of keys and of pictures
    flights = []
    n[READY] += 1
    while not n[STOP]:
        time.sleep(0.3)
        used, down, y, k = int(n[KEYS]), 0, float(f["start"]), 0
        begin, next_picture, flight = time.perf_counter() + 0.05, 0.0, []
        n[ATTEMPT] += 1
        n[ALIVE] = 1
        late = []                               # pictures on their way to the screen
        while not n[STOP] and k < len(xs):
            t = time.perf_counter()
            while k < len(xs) and begin + k / HZ <= t:
                while used < n[KEYS] and b.keys[used % EVENTS, 0] + felt <= begin + k / HZ:
                    down = int(b.keys[used % EVENTS, 1])
                    used += 1
                y = min(max(y + (rise[k] if down else -rise[k]), half[k]), 300 - half[k])
                flight.append((xs[k], y, down))
                k += 1
                if touch(T, M, which, ways, k - 1, xs[k - 1], y, half[k - 1]):
                    k = len(xs) + 1
            if t >= next_picture and k <= len(xs):
                late.append((t + shown, begin + k / HZ, y + rng.normal(0, noise)))
                next_picture = t + 1 / rate * rng.uniform(0.8, 1.4)
            while late and late[0][0] <= t:
                _, when, seen = late.pop(0)
                if n[SEEN] == 0 or b.n[BEGAN] != n[ATTEMPT]:
                    b.n[BEGAN] = n[ATTEMPT]
                i = int(n[SEEN])
                b.sights[i % SIGHTS] = late_time(when, shown, rng), seen
                n[SEEN] = i + 1
        n[AT] = flight[-1][0]
        flights.append((k == len(xs), np.array(flight)))
        n[ALIVE] = 0
        time.sleep(0.05)
    np.savez(out, won=np.array([w for w, _ in flights]), flights=np.array([*[v for _, v in flights], None], object)[:-1],
             allow_pickle=True)


def late_time(when, shown, rng):
    """The time that a picture seems to be from: when it was on the screen, not exactly known."""
    return when + shown + rng.normal(0, 0.0005)


# ---------------------------------------------------------------- the player
@numba.njit
def value(line, y, dead):
    f = y * Q
    j = int(f)
    if j < 0 or j >= len(line) - 1:
        return dead
    return (1 - f + j) * line[j] + (f - j) * line[j + 1]


@numba.njit
def choose(room, cost, rise, k, y, p, blur, turn=0.15, dead=1000.0):
    """The button for step k at height y when p is held."""
    c = np.zeros(2)
    for e in (-blur, -blur / 2, 0.0, blur / 2, blur):
        for q in range(2):
            z = y + e + (rise[k] if q else -rise[k])
            j = int(round(z * Q))
            if j < 0 or j >= room.shape[1] or room[k, j] <= 0:
                c[q] += dead
            else:
                g = room[k, j]
                c[q] += value(cost[k + 1, :, q], z, dead) + (30 * np.exp(-1.6 * g) if g < 8 else 0.0)
            c[q] += turn if q != p else 0.0
    return 1 if c[1] < c[0] else 0


@numba.njit
def flown(start, rise, edges, count, shift, steps, low, high):
    """Heights after every step if button changes at these times (in steps) are felt shift steps later."""
    y, down, i = start, 0, 0
    out = np.empty(steps + 1)
    out[0] = y
    for k in range(steps):
        while i < count and edges[i, 0] + shift <= k:
            down = int(edges[i, 1])
            i += 1
        y = min(max(y + (rise[k] if down else -rise[k]), low), high)
        out[k + 1] = y
    return out


@numba.njit
def follow(hyp, state, start, rise, edges, count, when, height, low, high):
    """Moves every guess on to the time of a picture and scores how well it explains the height there.

    hyp = (moment of the start, delay of a press), both in steps; state = (height, steps done, button, next edge, score).
    """
    for h in range(len(hyp)):
        zero, shift = hyp[h]
        y, k, down, i = state[h, 0], int(state[h, 1]), int(state[h, 2]), int(state[h, 3])
        until = min(int(np.floor(when - zero + 0.5)), len(rise))
        while k < until:
            while i < count and edges[i, 0] + shift <= k + zero:
                down = int(edges[i, 1])
                i += 1
            y = min(max(y + (rise[k] if down else -rise[k]), low), high)
            k += 1
        state[h, 0], state[h, 1], state[h, 2], state[h, 3] = y, k, down, i
        miss = (height - y) / 1.2
        state[h, 4] -= np.log(1 + miss * miss)


class Sense:
    """When the attempt began and how long a press takes to be felt. Every picture makes that surer.

    Times are in steps of the game since the first picture."""

    def __init__(self):
        self.prior, self.spread = 4.0, 2.5          # of the delay, learned from attempt to attempt

    def begin(self, start):
        zeros, shifts = np.arange(-6.0, 1.01, 0.25), np.arange(0.0, 9.01, 0.25)
        self.hyp = np.array([(z, s) for z in zeros for s in shifts])
        self.state = np.zeros((len(self.hyp), 5))
        self.state[:, 0] = start
        self.state[:, 4] = -0.5 * ((self.hyp[:, 1] - self.prior) / self.spread) ** 2
        self.best = self.hyp[self.state[:, 4].argmax()]

    def see(self, start, rise, edges, count, when, height):
        follow(self.hyp, self.state, start, rise, edges, count, when, height, 3.0, 297.0)
        w = np.exp(self.state[:, 4] - self.state[:, 4].max())
        self.best = (w[:, None] * self.hyp).sum(0) / w.sum()

    def end(self):
        w = np.exp(self.state[:, 4] - self.state[:, 4].max())
        mean = (w * self.hyp[:, 1]).sum() / w.sum()
        self.spread, self.prior = (0.4, mean) if self.spread > 1 else (0.4, 0.6 * self.prior + 0.4 * mean)


def play(plan, tries, seed, noise, rate, out):
    f = np.load(plan)
    room, cost, rise, start = f["room"].astype(np.float64), f["cost"].astype(np.float64), f["rise"], float(f["start"])
    xs, N = f["xs"], len(f["rise"])
    choose(room, cost, rise, 0, start, 0, 0.5)
    flown(start, rise, np.zeros((8, 2)), 0, 0.0, 10, 3.0, 297.0)
    b = Board()
    n = b.n
    p = mp.Process(target=game, args=(b.name, plan, seed, noise, rate, out), daemon=True)
    p.start()
    ctypes.windll.winmm.timeBeginPeriod(1)
    me = ctypes.windll.kernel32.GetCurrentThread()
    ctypes.windll.kernel32.SetThreadPriority(me, 2)             # presses must not wait for other programs
    sense, ends, seen_attempt, worst = Sense(), [], 0, []
    sense.begin(start)
    sense.see(start, rise, np.zeros((2000, 2)), 0, 0.0, start)
    while n[READY] < 1:
        time.sleep(0.01)
    try:
        while len(ends) < tries:
            if not n[ALIVE] or n[ATTEMPT] == seen_attempt:
                time.sleep(0.0005)
                continue
            seen_attempt, used = n[ATTEMPT], int(n[SEEN])
            sense.begin(start)
            edges, count, held = np.zeros((2000, 2)), 0, 0      # edges: in steps since the first picture
            did, origin, ready, off = np.zeros(N + 64, np.int8), None, 0, 0.0
            while n[ALIVE] and n[ATTEMPT] == seen_attempt:
                while used < n[SEEN]:
                    when, height = b.sights[used % SIGHTS]
                    used += 1
                    origin = origin or when
                    sense.see(start, rise, edges, count, (when - origin) * HZ, height)
                    miss = height - sense.state[sense.state[:, 4].argmax(), 0]
                    off += 0.15 * (miss - off) if abs(miss) < 10 else 0.0
                if origin is None:
                    continue
                zero, shift = sense.best
                now = (time.perf_counter() - origin) * HZ - zero + shift    # the step that would feel a press made now
                target = int(now) + AHEAD
                if target > ready and target < N:
                    begin = min(max(int(now) + 2, 0), N)
                    pressed = min(max(int(np.floor(now + 0.5)) + 1, 0), begin)       # until here the button is as it was pressed
                    plan_y, last = flown(start, rise, edges - np.array([zero, 0.0]), count, shift, pressed, 3.0, 297.0)[-1] + off, held
                    for m in range(pressed, begin):     # decided, but not pressed yet
                        last = int(did[m])
                        plan_y += rise[m] if last else -rise[m]
                    for m in range(begin, min(target + 2, N)):
                        last = choose(room, cost, rise, m, plan_y, last, 0.5)
                        did[m] = last
                        plan_y += rise[m] if last else -rise[m]
                    ready = target
                i = int(np.floor(now + 0.5))        # press when the middle before the step has come
                if 0 <= i < N and did[i] != held:
                    held = int(did[i])
                    t = time.perf_counter()
                    b.keys[int(n[KEYS]) % EVENTS] = t, held
                    n[KEYS] += 1
                    at = (t - origin) * HZ
                    edges[count] = at, held
                    count += 1
                    worst.append(at - zero + shift - (i - 0.5))
            if held:
                b.keys[int(n[KEYS]) % EVENTS] = time.perf_counter(), 0
                n[KEYS] += 1
            ends.append(n[AT])
            sense.end()
            print(f"try {len(ends)}: {'THROUGH' if n[AT] >= xs[-1] - 0.01 else f'to {n[AT]:.0f}'}, began {sense.best[0]:.2f} steps before the first picture, "
                  f"a press was felt after {sense.best[1]:.2f} steps, height off by {off:.1f}", flush=True)
    finally:
        n[STOP] = 1
        p.join(10)
        w = np.array(worst) * 1000 / HZ
        print(f"{sum(e >= xs[-1] - 0.01 for e in ends)} of {len(ends)} tries through; presses late by {np.median(w):.2f} ms (typical), "
              f"{np.quantile(w, 0.99):.1f} ms (99%), {w.max():.1f} ms (worst)")
        b.mem.close()
        b.mem.unlink()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("plan")
    a.add_argument("--tries", type=int, default=12)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--noise", type=float, default=0.5)
    a.add_argument("--rate", type=float, default=70)
    a.add_argument("--out", default="flights.npz")
    a = a.parse_args()
    play(a.plan, a.tries, a.seed, a.noise, a.rate, a.out)
