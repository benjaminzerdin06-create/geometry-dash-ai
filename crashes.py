"""Groups the crashes on a level by place, so the spot that fails most is worked on first.

    python crashes.py data/memory/490078_h.npz [--last 10]

It only uses what the player itself saw: the crash positions and the map it made of the level.
"""
import argparse

import numpy as np

from look import PORTAL
from memory import Map
from sim import SHIP

NEAR = 45                       # crashes closer together than this are the same spot
NAMES = {0: "a block", 1: "a spike"}


def groups(deaths):
    """Splits (x, y) crashes into spots, the one with the most crashes first."""
    spots = []
    for d in deaths[np.argsort(deaths[:, 0])]:
        if spots and d[0] - spots[-1][-1][0] < NEAR:
            spots[-1].append(d)
        else:
            spots.append([d])
    return sorted((np.array(s) for s in spots), key=lambda s: -len(s))


def cause(boxes, x, y):
    """What was closest to the player when it crashed: its name and the distance in units."""
    b = boxes[boxes[:, 0] <= 1]
    if not len(b):
        return "nothing it knows of", 99.0
    dx = np.maximum(np.maximum(b[:, 1] - x - 15, x - 15 - b[:, 3]), 0)
    dy = np.maximum(np.maximum(b[:, 2] - y - 15, y - 15 - b[:, 4]), 0)
    far = np.hypot(dx, dy)
    i = int(far.argmin())
    return (NAMES[int(b[i, 0])] if far[i] < 15 else "nothing it knows of"), float(far[i])


def flying(boxes, x):
    gates = boxes[(boxes[:, 0] == PORTAL) & (boxes[:, 5] < 3) & (boxes[:, 1] < x)]
    return len(gates) > 0 and gates[gates[:, 1].argmax(), 5] == SHIP


def report(deaths, boxes, last=0):
    """Lines of text: every spot with its number of crashes, most first."""
    deaths = np.asarray(deaths, float).reshape(-1, 2)
    if last:
        deaths = deaths[-last:]
    if not len(deaths):
        return ["no crashes yet"]
    lines, count = [], {}
    for spot in groups(deaths):
        hits = [cause(boxes, *d)[0] for d in spot]
        for h in hits:
            count[h] = count.get(h, 0) + 1
        x = spot[:, 0].mean()
        lines.append(f"{len(spot)}x at {x:.0f} ({'ship' if flying(boxes, x) else 'on foot'}), "
                     f"heights {spot[:, 1].min():.0f} to {spot[:, 1].max():.0f}, hit {max(set(hits), key=hits.count)}")
    total = ", ".join(f"{k} {v}" for k, v in sorted(count.items(), key=lambda c: -c[1]))
    return [f"{len(deaths)} crashes: {total}"] + lines


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("memory")
    a.add_argument("--last", type=int, default=0, help="only the newest crashes")
    a = a.parse_args()
    m = np.load(a.memory)
    print("\n".join(report(m["deaths"], Map(0, (m["sum"], m["seen"])).boxes(), a.last)))
