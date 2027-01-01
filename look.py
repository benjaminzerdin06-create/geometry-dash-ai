"""The second AI's decisions: plans again and again using only what is visible ahead.

    python look.py LEVEL [LEVEL...]     # test it in the simulator
"""
import argparse
import time

import numpy as np

from levels import HAZARD, PORTAL, SOLID, Level
from sim import FRAME, HZ, MODE, SHIP, SPEED, index, plan, start_state, step

AHEAD = 330.0       # units visible in front of the player
ROOM = (8, 4)       # units that a ship should stay away from everything, if there is a way
EARLY = 10          # and times that as far before it, or every new plan puts off the turn again
KEEP = 300          # routes compared at once: more is safer but slower
EVERY = 8           # frames played before deciding again (8 frames = 133 ms)


def decide(boxes, x, state, ahead=AHEAD, keep=KEEP, old=(0, 0), dark=None):
    """Buttons for the coming frames, from the boxes seen so far (sorted by left side)."""
    seen = boxes[:np.searchsorted(boxes[:, 1], x + ahead)]
    return plan(seen, x + ahead, start=state.copy(), x=x, keep=keep, old=old, dark=dark)[0]


def roomy(boxes, margin, ship=False):
    """The same map with more room around spikes and the fronts of blocks wherever the player is a ship.

    A real ship wobbles around its path, so a path that only just fits is a bad one. But it can slide
    along the top or the bottom of blocks. ship = whether the player is a ship at the start of this map.
    """
    out, change = boxes.copy(), boxes[(boxes[:, 0] == PORTAL) & (boxes[:, 5] < 10)]
    before = np.searchsorted(change[:, 1], boxes[:, 1], side="right")
    mode = np.r_[1.0 if ship else 0.0, change[:, 5]][before] == 1
    grow = mode & (boxes[:, 0] == HAZARD)
    out[grow, 2] -= margin
    out[grow, 4] += margin
    out[grow, 1] -= EARLY * margin
    solid, guards = boxes[boxes[:, 0] == SOLID], []
    for b in boxes[mode & (boxes[:, 0] == SOLID)]:      # something deadly in front of it, unless that is another block
        before = solid[(solid[:, 1] < b[1] - 1) & (solid[:, 3] > b[1] - 1)]
        top = not ((before[:, 4] > b[4] - 1) & (before[:, 2] < b[4])).any()
        bottom = not ((before[:, 2] < b[2] + 1) & (before[:, 4] > b[2])).any()
        if top or bottom:
            guards.append([HAZARD, b[1] - EARLY * margin, b[2] - margin * bottom + 1, b[1], b[4] + margin * top - 1, 0, 0])
    out = np.vstack([out, np.reshape(guards, (-1, boxes.shape[1]))])
    return out[np.argsort(out[:, 1], kind="stable")]


def decide_seen(boxes, sure, x, state, ahead=AHEAD, keep=KEEP, old=(0, 0), dark=None):
    """Like decide, but if everything ahead looks blocked, ignores what might be a mistake.

    sure = the map without what might be a mistake, or a function that makes it.
    dark = how low and how high every column of the level was ever seen, see plan().
    """
    if state[MODE] == SHIP:
        for room in ROOM:
            presses = decide(roomy(boxes, room, True), x, state, ahead, keep // 2, old, dark)
            if len(presses) * FRAME * SPEED / HZ >= ahead - 10:
                return presses
    presses = decide(boxes, x, state, ahead, keep, old, dark)
    if len(presses) * FRAME * SPEED / HZ < ahead - 10:
        other = decide(sure() if callable(sure) else sure, x, state, ahead, keep, old, dark)
        if len(other) > len(presses):
            return other
    return presses


def play(lv, ahead=AHEAD, keep=KEEP):
    """Plays a level in the simulator. Returns (x reached, ms taken by each decision)."""
    lo, hi = index(lv.boxes, lv.end)
    s, x, ms = start_state(), 0.0, []
    while x < lv.end - 340:
        t = time.perf_counter()
        presses = decide(lv.boxes, x, s, ahead, keep)
        ms.append((time.perf_counter() - t) * 1000)
        if not len(presses):
            break
        for b in presses[:EVERY]:
            for _ in range(FRAME):
                x += SPEED / HZ
                if step(s, x, int(b), lv.boxes, lo, hi) <= 0:
                    return x, ms
    return x, ms


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("levels", type=int, nargs="+")
    a.add_argument("--ahead", type=float, default=AHEAD)
    a.add_argument("--keep", type=int, default=KEEP)
    a = a.parse_args()
    for n in a.levels:
        lv = Level(n)
        x, ms = play(lv, a.ahead, a.keep)
        share = min(100 * x / (lv.end - 340), 100)
        print(f"level {n}: {share:.0f}% (x={x:.0f}), decisions take {np.median(ms):.0f} ms, "
              f"slowest {np.sort(ms)[-3]:.0f} ms", flush=True)
