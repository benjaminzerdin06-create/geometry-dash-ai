"""Plays a level that drill.py has learned, 60 decisions a second.

    python pilot.py LEVEL... --exam 10          # in a quick copy of the game: no pictures, but everything arrives late and is a bit off

It never knows exactly what the player is doing: the screen is late, a key works a moment after it is
pressed, and heights are off by a pixel. So it keeps a crowd of players that all did the same, each with
its own luck, throws out the ones that are not where the screen shows the player, and presses what is best
for the rest of them together.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from drill import AIM, BASE, LUCK, SKILLS, WAYS, Skill, frame, judge, load, step_back
from sim import CUBE, BALL, CEIL, COINS, FLIP, FLOOR, FRAME, GROUND, HELD, HZ, K, MODE, NS, ONE, ROBOT, SPIDER, SMALL, SPEED, TWO, VY, WAVE, Y, step
from camera import FIRST, REST

PX = 2.25                       # pixels a unit
TOP, BOTTOM = 202.5, 450.0      # rows between which the camera keeps a cube, turned over if it falls up
CROWD = 160                     # players in the crowd
PAST = 8                        # button changes that are remembered
SURE = 1.6                      # pixels that a height is off, typically
SHAKY = 1.0                     # steps that a picture is older or newer than it should be, typically
STRAY, WIDE = 0.05, 30.0        # how often a height is wrong, because something hides a part of the player, and by how many pixels
GONE = 10                       # pictures in a row that no one in the crowd explains, until it looks for the player anew
NEVER = 1 << 40


@njit(cache=True)
def camera(s, floor):
    """The floor's row one sixtieth of a second later."""
    if s[TWO]:                      # with two players it looks at the middle of their area
        want = 360 + (s[FLOOR] + s[CEIL]) / 2 * PX
    elif s[MODE] == CUBE or s[MODE] == ROBOT:
        row = floor - s[Y] * PX
        top, bottom = (720 - BOTTOM, 720 - TOP) if s[FLIP] else (TOP, BOTTOM)
        want = max(floor + max(top - row, 0) - max(row - bottom, 0), REST)
    else:
        want = (628 if s[MODE] == BALL else 697.5) + s[FLOOR] * PX
    return floor + (want - floor) / 10


@njit(cache=True)
def carry(S, C, N, T, turn, press, k1, boxes, lo, hi, gone):
    """Moves the crowd on to step k1. N = the step where each player is now, T = how far its clock is ahead.
    turn[p, j] = the first step that player p does with button press[j]."""
    for p in range(len(S)):
        if gone[p]:
            continue
        s, last_one = S[p], int(np.round(k1 + T[p]))
        for k in range(N[p] + 1, last_one + 1):
            down, last = s[HELD], -1
            for j in range(PAST):
                if last < turn[p, j] <= k:
                    last, down = turn[p, j], press[j]
            if step(s, k * SPEED / HZ, int(down), boxes, lo, hi) <= 0:
                gone[p] = True
                break
            if k % FRAME == 0:
                C[p] = camera(s, C[p])
        N[p] = max(N[p], last_one)


@njit(cache=True)
def fit(off, v, sure, stray):
    """How well a height fits that is off by so many pixels, and how far off that is for something so fast."""
    loose = np.sqrt(sure ** 2 + (v * K * PX * SHAKY) ** 2)      # when it is fast, a bit too early or late makes more of a difference
    return np.exp(-0.5 * (off / loose) ** 2) * sure / loose + stray * np.exp(-0.5 * (off / WIDE) ** 2) + 1e-6, abs(off) * sure / loose


@njit(cache=True)
def weigh(S, C, W, gone, row, row2, sure, stray):
    """How well each player of the crowd fits to the row where the player was seen, or to both rows if there are two players:
    nobody knows which is which. row2 = nan if only one was seen. Returns how far off the best one is."""
    best = 1e9
    for p in range(len(S)):
        if gone[p]:
            W[p] = 0
            continue
        s = S[p]
        one = C[p] - s[Y] * PX
        g, off = fit(one - row, s[VY], sure, stray)
        if s[TWO]:
            two = C[p] - s[ONE + Y] * PX
            h, far = fit(two - row, s[ONE + VY], sure, stray)
            if np.isnan(row2):
                g, off = (g + h) / 2, min(off, far)
            else:
                g2, off2 = fit(two - row2, s[ONE + VY], sure, stray)
                h2, far2 = fit(one - row2, s[VY], sure, stray)
                g, off = (g * g2 + h * h2) / 2, min(max(off, off2), max(far, far2))
        elif not np.isnan(row2):                        # there are two on the screen, but not here
            g *= stray
        best = min(best, off)
        W[p] *= g
    return best


@njit(cache=True)
def draw_again(S, C, D, N, T, W, turn, gone, shake, seed):
    """Lets the players that fit best take the places of the others, each a little different."""
    np.random.seed(seed)
    n, total = len(S), W.sum()
    if total <= 0:
        return False
    S0, C0, D0, N0, T0, W0, turn0 = S.copy(), C.copy(), D.copy(), N.copy(), T.copy(), W.copy(), turn.copy()
    at, q, left = (np.random.random()) / n, 0, W0[0] / total
    for p in range(n):
        while at > left and q < n - 1:
            q += 1
            left += W0[q] / total
        at += 1 / n
        S[p], C[p], D[p], turn[p] = S0[q], C0[q], D0[q] + np.random.normal(0, 0.05), turn0[q]
        N[p], T[p] = N0[q], T0[q] + np.random.normal(0, 0.15 * shake)
        gone[p] = False
        W[p] = 1 / n
        if not S[p, GROUND] and S[p, MODE] != CUBE and S[p, MODE] != BALL and S[p, MODE] != ROBOT and S[p, MODE] != SPIDER:
            dy, dv = np.random.normal(0, 0.25 * shake), np.random.normal(0, 0.08 * shake)
            S[p, Y] += dy
            if S[p, MODE] != WAVE:
                S[p, VY] += dv
            if S[p, TWO] and not S[p, ONE + GROUND] and S[p, ONE + MODE] == S[p, MODE]:     # the same button moves the other one the opposite way
                S[p, ONE + Y] -= dy + np.random.normal(0, 0.05 * shake)
                if S[p, MODE] != WAVE:
                    S[p, ONE + VY] -= dv + np.random.normal(0, 0.01 * shake)
        C[p] += np.random.normal(0, 0.2)
    return True


@njit(cache=True)
def decide(S, W, N, gone, turn, press, i, table, boxes, lo, hi, coin, luck):
    """How good it is to keep the button in frame i and to change it, for the whole crowd."""
    keep = change = 0.0
    k0, now = FRAME * i + BASE, 0
    newest = -1
    for j in range(PAST):
        if press[j] >= 0 and (newest < 0 or turn[0, j] >= turn[0, newest]):
            newest = j
    button = press[newest] if newest >= 0 else 0
    s, out, w = np.empty(NS), np.empty((WAYS, NS)), np.empty(WAYS)
    for p in range(len(S)):
        if gone[p] or W[p] <= 0:
            continue
        s[:] = S[p]
        alive = True
        for k in range(N[p] + 1, k0 + 1):
            down, last = s[HELD], -1
            for j in range(PAST):
                if last < turn[p, j] <= k:
                    last, down = turn[p, j], press[j]
            if step(s, k * SPEED / HZ, int(down), boxes, lo, hi) <= 0:
                alive = False
                break
        if not alive:
            continue
        frame(s, k0, boxes, lo, hi, coin, out, w)
        for k in range(WAYS):
            if w[k] > 0:
                w[k] *= judge(out[k], i + 1, table, boxes, lo, hi, coin)
        if (s[HELD] > 0) == (button > 0):
            other = luck[FRAME] * w[0]
            for k in range(FRAME):
                other += luck[k] * w[k + 1]
            keep += W[p] * w[0]
            change += W[p] * other
        else:                                           # it has not felt the last change yet
            wait = min(max(turn[p, newest] - k0 - 1, 0), FRAME - 1)
            keep += W[p] * w[1 + wait]
            change += W[p] * w[0]
    return keep, change


class Pilot:
    """Decides about the button. Times are in steps of the game's clock, as the screen shows it."""

    def __init__(self, skill, delay=0.0, unsure=1.2, jitter=1.0, clock=1.0, seed=0, luck=LUCK):
        """delay = how many steps after a key is pressed the screen shows the first picture of that, and unsure = how well
        that is known. jitter = how different that is from press to press. clock = how well the start is known, in steps."""
        self.skill, self.luck, self.rng, self.jitter = skill, luck, np.random.default_rng(seed), jitter
        n = CROWD
        self.S = np.repeat(skill.start[None].astype(np.float64), n, 0)
        self.C, self.D, self.W = np.full(n, float(FIRST)), self.rng.normal(delay, unsure, n), np.full(n, 1 / n)
        self.N, self.T = np.full(n, BASE, np.int64), self.rng.normal(0, clock, n)
        self.turn, self.press = np.full((n, PAST), NEVER, np.int64), np.full(PAST, -1, np.int64)
        self.gone, self.used, self.down = np.zeros(n, bool), 0, 0
        self.lost, self.off, self.rows = 0, 0.0, []
        self.blank = self.saved = 0                     # pictures without anyone left, and how often it had to start anew
        self.args = skill.boxes, skill.lo, skill.hi

    def pressed(self, at, down):
        """The button was changed when the screen's clock was at this step."""
        j = self.used % PAST
        self.turn[:, j] = np.ceil(at + self.T + self.D + self.rng.normal(0, self.jitter, len(self.D))).astype(np.int64)
        older = self.turn[:, (j - 1) % PAST]
        if self.used:                                   # changes stay in their order
            self.turn[:, j] = np.maximum(self.turn[:, j], np.where(older == NEVER, 0, older + 1))
        self.press[j] = down
        self.used += 1
        self.down = down

    def see(self, k, row, row2=None, sure=SURE):
        """A picture of step k shows the player in this row (None = it was not found), and a second one in row2, in any order."""
        if row is None:
            row, row2 = row2, None
        before = self.S.copy(), self.W.copy(), self.gone.copy()
        carry(self.S, self.C, self.N, self.T, self.turn, self.press, k, *self.args, self.gone)
        if self.gone.all():
            if row is None:                             # maybe it crashed, maybe they are all wrong: wait until it is seen
                self.S, self.W, self.gone = before
                self.N[:] = np.maximum(self.N, k)
                self.blank += 1
                return self.blank < 20
            self.recover(k, row, before)
        self.blank = 0
        if row is None:
            return True
        self.off = weigh(self.S, self.C, self.W, self.gone, row, np.nan if row2 is None else row2, sure, STRAY)
        self.rows = (self.rows + [(k, row)])[-6:]
        self.lost = self.lost + 1 if self.off > 6 else 0
        total = self.W.sum()
        if total > 0:
            self.W /= total
            if 1 / (self.W ** 2).sum() < CROWD / 2 or self.gone.any():
                draw_again(self.S, self.C, self.D, self.N, self.T, self.W, self.turn, self.gone, 1.0, int(self.rng.integers(1 << 30)))
        if self.lost >= GONE:
            self.search(row, row2)
        return True

    def recover(self, k, row, before):
        """Everyone in the crowd crashed, but the player is still there: goes on from just before that, where it is seen."""
        S, W, gone = before
        W = np.where(gone, 0, W)
        self.S[:] = S[self.rng.choice(CROWD, CROWD, p=W / W.sum())] if W.sum() > 0 else S
        seen = [q for q in self.rows[-3:] if k - q[0] < 30] + [(k, row)]
        v = -np.polyfit([q[0] - k for q in seen], [q[1] for q in seen], 1)[0] / PX / K if len(seen) > 2 else self.S[:, VY]
        self.S[:, Y] = (self.C - row) / PX + self.rng.normal(0, 0.7, CROWD)
        self.S[:, VY] = v + self.rng.normal(0, 1.5, CROWD)
        self.S[:, GROUND] = 0
        self.N[:] = np.maximum(self.N, k)
        self.gone[:], self.W[:] = False, 1 / CROWD
        self.saved += 1

    def search(self, row, row2=None):
        """Half of the crowd starts anew from where the player was seen, because no one else is there."""
        n = CROWD // 2
        k, r = np.array(self.rows[-4:], float).T
        if self.S[:, TWO].any():                        # both rows, and each half of them believes in another order
            self.S[:n] = self.S[int(np.argmax(self.W))]
            if self.S[0, TWO]:
                rows = np.array([row, row if row2 is None else row2])
                for o, mine in ((0, rows), (ONE, rows[::-1])):
                    which = np.arange(n) % 2
                    seen = mine[which]
                    if row2 is not None:
                        self.S[:n, o + Y] = (self.C[:n] - seen) / PX + self.rng.normal(0, 0.5, n)
                    self.S[:n, o + VY] += self.rng.normal(0, 1.5, n)
                    self.S[:n, o + GROUND] = 0
                self.gone[:n], self.W[:], self.lost = False, 1 / CROWD, 0
                return
        y = (self.C[:n] - row) / PX
        v = -np.polyfit(k - k[-1], r, 1)[0] / PX / K if len(k) > 2 else 0.0
        self.S[:n, Y] = y + self.rng.normal(0, 0.5, n)
        self.S[:n, VY] = v + self.rng.normal(0, 1.5, n)
        self.S[:n, GROUND] = 0
        self.gone[:n] = False
        self.W[:] = 1 / CROWD
        self.lost = 0

    def choose(self, i):
        """Should the button change in frame i?"""
        keep, change = decide(self.S, self.W, self.N, self.gone, self.turn, self.press, i, self.skill.table, *self.args, self.skill.coin, self.luck)
        return change > keep * 1.0001, keep, change


# ---------------------------------------------------------------- a quick copy of the game
class Copy:
    """The game without its pictures. It makes so many pictures a second, shows each a moment late, and takes keys only as often."""

    def __init__(self, skill, rng, rate=120, lag=1.0, noise=1.0, miss=0.03):
        self.skill, self.rng, self.rate, self.noise, self.miss = skill, rng, rate, noise, miss
        self.s, self.floor, self.k, self.alive = skill.start.astype(np.float64).copy(), float(FIRST), BASE, True
        self.t0 = float(rng.uniform(0, 1 / rate))       # when a picture comes
        self.lag = lag / 60 + float(rng.uniform(0, 0.004))       # how late the screen shows it
        self.keys, self.down, self.frames = [], 0, 0
        self.shown = [(-1.0, BASE, FIRST - self.s[Y] * PX, None)]

    def until(self, t):
        """Goes on to time t. Time 0 is the start of step 0."""
        while True:
            at = self.t0 + self.frames / self.rate
            if at > t or not self.alive:
                return
            self.frames += 1
            k1 = int((at + self.rng.normal(0, 0.0003)) * HZ)
            while self.keys and self.keys[0][0] <= at:
                self.down = self.keys.pop(0)[1]
            while self.k < k1 and self.alive:
                self.k += 1
                self.alive = step(self.s, self.k * SPEED / HZ, self.down, self.skill.boxes, self.skill.lo, self.skill.hi) > 0
                if self.k % FRAME == 0:
                    self.floor = camera(self.s, self.floor)
            self.shown.append((at + self.lag, self.k, self.floor - self.s[Y] * PX if self.alive else None,
                               self.floor - self.s[ONE + Y] * PX if self.alive and self.s[TWO] else None))

    def picture(self, t):
        """The newest picture on the screen at time t: which step it shows, and the rows of the players, in any order."""
        new = [q for q in self.shown if q[0] <= t]
        if not new:
            return None
        self.shown = self.shown[self.shown.index(new[-1]):]
        _, k, *rows = new[-1]
        rows = [self.blur(row) for row in rows]
        return k, *(rows if self.rng.random() < 0.5 else rows[::-1])

    def blur(self, row):
        if row is None or self.rng.random() < self.miss:
            return None
        return row + self.rng.normal(0, 40 if self.rng.random() < 0.003 else self.noise)


def one(skill, seed, rate=120, watch=False, **how):
    """One try in the quick copy. Returns how far it got, if it finished, and its coins."""
    rng = np.random.default_rng(seed)
    game, t, seen, i = Copy(skill, rng, rate, lag=float(rng.uniform(0.5, 1.5)), **how), 0.0, -1, 0
    # the clock of the screen is as late as the newest picture can be
    late = game.lag * HZ + rng.normal(0, 0.5)
    wait = HZ / rate                                    # steps between two pictures
    pilot = Pilot(skill, delay=late + 0.5 * wait, seed=seed, jitter=0.3 + 0.3 * wait)
    notes = []
    end = skill.reached
    grab = 0.0
    delay = float(pilot.D.mean())
    while True:
        # the key for frame i has to be sent so that it works AIM steps after the frame begins
        send = (FRAME * i + BASE + AIM + 1 - delay - 0.5 + late) / HZ
        while grab + 0.004 < send - 0.002:              # pictures that it can look at before that
            game.until(grab)
            got = game.picture(grab)
            if got is not None and got[0] != seen:
                seen, *rows = got
                if not pilot.see(seen, *rows) and watch:
                    notes.append((seen, "everyone in the crowd crashed"))
            grab += float(rng.uniform(0.009, 0.014))
        if not game.alive or game.k * SPEED / HZ >= end - 2 or i + 2 >= skill.frames:
            return game.k * SPEED / HZ, game.alive, int(game.s[COINS]), notes
        change, keep, other = pilot.choose(i)
        if watch:
            notes.append((i, game.k, game.s.copy(), pilot.S[:, Y].mean(), pilot.S[:, Y].std(), pilot.S[:, VY].mean(), keep, other, pilot.down, pilot.off, pilot.D.mean()))
        if change:
            pilot.pressed(send * HZ - late, 1 - pilot.down)
            game.keys.append((send + abs(rng.normal(0, 0.0005)), pilot.down))
        delay = float(pilot.D @ pilot.W)
        i += 1
        game.until(send)


def sit(job):
    """One try of an exam, in a process of its own."""
    number, seed, rate = job
    if number not in sit.skills:
        sit.skills = {number: Skill.load(SKILLS / str(number))}
    far, alive, coins, _ = one(sit.skills[number], seed, rate)
    return number, far, alive, coins


sit.skills = {}


def exam(levels, tries, rate=120, workers=7):
    jobs = [(n, 1000 * n + t, rate) for n in levels for t in range(tries)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(sit, jobs, chunksize=max(tries // 2, 1)))
    passed = []
    for n in levels:
        _, end, clock = load(n)
        mine = [r for r in results if r[0] == n]
        won = [r for r in mine if r[2]]
        died = sorted(round(float(clock.to_x(r[1]))) for r in mine if not r[2])
        passed.append(len(won) / tries)
        print(f"level {n}: {len(won)} of {tries} tries, coins {[r[3] for r in won]}, crashes at {died}", flush=True)
    return passed


if __name__ == "__main__":
    step_back()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("levels", type=int, nargs="+")
    a.add_argument("--exam", type=int, default=10)
    a.add_argument("--rate", type=int, default=120, help="pictures a second of the game: that often it takes keys")
    a.add_argument("--workers", type=int, default=7)
    a = a.parse_args()
    t = time.time()
    exam(a.levels, a.exam, a.rate, a.workers)
    print(f"{time.time() - t:.0f} s")
