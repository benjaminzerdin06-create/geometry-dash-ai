"""Teaches the second AI to see, from runs recorded with play.py --record data/LEVEL.npz.

    python teach.py --hold 5 8 [--seconds 60]     # keep levels 5 and 8 as an exam
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from levels import SOLID, Level
from see import COLS, NAMES, ROWS, Net, H, R, W, truth

HERE = Path(__file__).parent


def floors(lv, pictures, notes, want):
    """The floor's row in every picture, or nan if unclear: a guess from the player's
    height, then moved until the blocks' tops and bottoms match the picture."""
    solid = lv.boxes[lv.boxes[:, 0] == SOLID]
    out = np.full(len(notes), np.nan)
    steady = False                          # the last ship or ball picture was where expected
    for i, (x, row, _) in enumerate(notes):
        w = want[min(np.searchsorted(want[:, 0], x), len(want) - 1)]
        guess = {1: 697.5 + w[5] * 2.25, 2: 628 + w[5] * 2.25}.get(int(w[4]), row + w[1] * 2.25)
        grey = cv2.cvtColor(pictures[i], cv2.COLOR_BGR2GRAY)
        edge = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1)), 200)
        near = solid[(solid[:, 3] > x - 180) & (solid[:, 1] < x + 300)]
        tops = {}
        for b in near:                      # sides shared by two blocks cancel out
            for side in (b[2], b[4]):
                key = (round(b[1]), round(b[3]), round(side))
                tops[key] = tops.get(key, 0) + 1
        lines = [(l, r, y) for (l, r, y), n in tops.items() if n == 1]
        if len(lines) < 4:
            out[i] = guess
            continue
        moves = np.arange(-60, 61, 2)
        score = np.zeros(len(moves))
        count = np.zeros(len(moves))
        for l, r, y in lines:
            a, b = int((469.5 + (l - x) * 2.25) / 2) + 3, int((469.5 + (r - x) * 2.25) / 2) - 3
            rows = np.round((guess + moves - y * 2.25) / 2).astype(int)
            ok = (rows > 2) & (rows < 357)
            if b <= max(a, 0) or b >= 640:
                continue
            strip = edge[:, max(a, 0):b].mean(1)
            score[ok] += np.maximum(strip[rows[ok]], strip[rows[ok] - 1])
            count[ok] += 1
        value = np.where(count >= 3, score / np.maximum(count, 1), 0)
        top = int(value.argmax())
        rest = value[np.abs(moves - moves[top]) > 8].max()
        if value[top] > 25 and value[top] > 1.15 * rest:
            out[i] = guess + moves[top]
            steady = w[4] != 0 and abs(moves[top]) <= 4
        elif steady and w[4] != 0:          # the camera does not move in these sections
            out[i] = guess
    return out


def spots(level, each, rng):
    """Small picture pieces with their labels, with rare things picked more often."""
    d = np.load(HERE / "data" / f"{level}.npz")
    pictures, notes, want = d["pictures"], d["notes"], d["want"]
    lv = Level(level)
    where = floors(lv, pictures, notes, want)
    X, Y = [], []
    for i in np.nonzero(~np.isnan(where))[0]:
        lab = truth(lv.boxes, notes[i, 0], where[i]).ravel()
        n = np.bincount(lab, minlength=6)
        p = 1 / np.sqrt(n[lab])
        pick = rng.choice(len(lab), each, replace=False, p=p / p.sum())
        small = cv2.resize(pictures[i], (W, H), interpolation=cv2.INTER_AREA)
        pad = cv2.copyMakeBorder(small, R, R, R, R, cv2.BORDER_REPLICATE)
        view = np.lib.stride_tricks.sliding_window_view(pad, (2 * R + 1, 2 * R + 1), axis=(0, 1))
        r, c = np.unravel_index(pick, (len(ROWS), len(COLS)))
        X.append(view[ROWS[r], COLS[c]].reshape(each, -1).copy())
        Y.append(lab[pick])
    print(f"level {level}: {len(X)} of {len(notes)} pictures used", flush=True)
    return np.concatenate(X), np.concatenate(Y).astype(int)


def even(v):
    """The same brightness clean-up as in see.patches."""
    v = v.astype(np.float32).reshape(len(v), 3, -1) / 255
    v -= v.mean((1, 2), keepdims=True)
    return v / (v.std((1, 2), keepdims=True) + 0.05)


def exam(net, x, y):
    q = np.concatenate([net.run(even(x[i:i + 20000]).reshape(-1, x.shape[1]))[-1].argmax(1)
                        for i in range(0, len(x), 20000)])
    return " ".join(f"{NAMES[c]} {100 * (q[y == c] == c).mean():.0f}/{100 * (y[q == c] == c).mean() if (q == c).any() else 0:.0f}"
                    for c in range(6) if (y == c).any())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--hold", type=int, nargs="*", default=[])
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--each", type=int, default=150)
    a.add_argument("--out", default="eyes.npz")
    a = a.parse_args()
    rng = np.random.default_rng(0)
    levels = sorted(int(p.stem) for p in (HERE / "data").glob("*.npz"))
    sets = {n: spots(n, a.each, rng) for n in levels}
    X = np.concatenate([sets[n][0] for n in levels if n not in a.hold])
    Y = np.concatenate([sets[n][1] for n in levels if n not in a.hold])
    print("training spots", len(X), dict(zip(NAMES, np.bincount(Y, minlength=6).tolist())), flush=True)
    net, begin, k = Net(), time.time(), 0
    weight = np.ones(6, np.float32)
    while (gone := time.time() - begin) < a.seconds:
        i = rng.integers(0, len(X), 512)
        x = even(X[i])[:, rng.permutation(3)]       # any colour scheme must look familiar
        if rng.random() < 0.3:
            x = -x
        x += rng.normal(0, 0.1, x.shape).astype(np.float32)
        net.learn(x.reshape(512, -1), Y[i], weight, rate=1e-3 * max(1 - gone / a.seconds, 0.05))
        k += 1
    net.save(HERE / a.out)
    print(f"{k} steps. Found % / correct %:")
    for n in levels:
        print(f"  level {n}{' (never seen)' if n in a.hold else ''}: {exam(net, *sets[n])}")


if __name__ == "__main__":
    main()
