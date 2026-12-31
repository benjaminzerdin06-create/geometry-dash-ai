"""The second AI's decisions: plans again and again using only what is visible ahead.

    python look.py LEVEL [LEVEL...]     # test it in the simulator
"""
import argparse
import time

import numpy as np

from levels import Level
from sim import FRAME, HZ, SPEED, index, plan, start_state, step

AHEAD = 330.0       # units visible in front of the player
KEEP = 300          # routes compared at once: more is safer but slower
EVERY = 8           # frames played before deciding again (8 frames = 133 ms)


def decide(boxes, x, state, ahead=AHEAD, keep=KEEP, old=(0, 0)):
    """Buttons for the coming frames, from the boxes seen so far (sorted by left side)."""
    seen = boxes[:np.searchsorted(boxes[:, 1], x + ahead)]
    return plan(seen, x + ahead, start=state.copy(), x=x, keep=keep, old=old)[0]


def decide_seen(boxes, sure, x, state, ahead=AHEAD, keep=KEEP, old=(0, 0)):
    """Like decide, but if everything ahead looks blocked, ignores what might be a mistake."""
    presses = decide(boxes, x, state, ahead, keep, old)
    if len(presses) * FRAME * SPEED / HZ < ahead - 10:
        other = decide(sure, x, state, ahead, keep, old)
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
