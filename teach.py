"""Teaches the second AI to see, from runs recorded with play.py --record data/LEVEL.npz.

    python teach.py --hold 5 8 [--seconds 60]     # keep levels 5 and 8 as an exam
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from levels import SOLID, Level
from see import COLS, NAMES, ROWS, H, Net, W, even, pieces, ready, truth

HERE = Path(__file__).parent


def floors(lv, pictures, notes, want):
    """The floor's row in every picture, or nan if unclear: a guess from the player's
    height, then moved until the blocks' tops and bottoms match the picture."""
    solid = lv.boxes[lv.boxes[:, 0] == SOLID]
    out = np.full(len(notes), np.nan)
    for i, (x, row, _) in enumerate(notes):
        w = want[min(np.searchsorted(want[:, 0], x), len(want) - 1)]
        before = want[min(np.searchsorted(want[:, 0], x - 300), len(want) - 1)]
        steady = w[4] != 0 and before[4] == w[4] and before[5] == w[5]     # the camera has settled
        guess = {1: 697.5 + w[5] * 2.25, 2: 628 + w[5] * 2.25, 3: 697.5 + w[5] * 2.25}.get(int(w[4]), row + w[1] * 2.25)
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
        elif steady:
            out[i] = guess
    # the camera glides, so a jump that is undone in the very next picture was a misreading
    for i in range(1, len(out) - 1):
        near = abs(notes[i + 1, 0] - notes[i - 1, 0]) < 120
        if near and abs(out[i] - out[i - 1]) > 25 and abs(out[i + 1] - out[i - 1]) < 10:
            out[i] = np.nan
    return out


def prepare(level):
    """Small pictures and their labels, kept on disk because working them out takes a while."""
    cv2.setNumThreads(2)
    path = HERE / "data" / "small" / f"{level}.npz"
    source = HERE / "data" / f"{level}.npz"
    rules = [source, HERE / "see.py", HERE / "levels.py"]       # what the labels depend on
    if not path.exists() or path.stat().st_mtime < max(p.stat().st_mtime for p in rules):
        d = np.load(source)
        pictures, notes, want = d["pictures"], d["notes"], d["want"]
        lv = Level(level)
        where = floors(lv, pictures, notes, want)
        good = np.nonzero(~np.isnan(where))[0]
        path.parent.mkdir(exist_ok=True)
        np.savez(path, x=np.stack([ready(pictures[i]) for i in good]),
                 y=np.stack([truth(lv.boxes, notes[i, 0], where[i]) for i in good]))
    return level


def spots(level, each):
    """Small picture pieces with their labels, with rare things picked more often."""
    rng = np.random.default_rng(level)
    d = np.load(HERE / "data" / f"{level}.npz")
    pictures, notes, want = d["pictures"], d["notes"], d["want"]
    lv = Level(level)
    where = floors(lv, pictures, notes, want)
    X, Y = [], []
    for i in np.nonzero(~np.isnan(where))[0]:
        lab = truth(lv.boxes, notes[i, 0], where[i]).ravel()
        n = np.bincount(lab, minlength=len(NAMES))
        p = 1 / np.sqrt(n[lab])
        pick = rng.choice(len(lab), each, replace=False, p=p / p.sum())
        small = cv2.resize(pictures[i], (W, H), interpolation=cv2.INTER_AREA)
        r, c = np.unravel_index(pick, (len(ROWS), len(COLS)))
        X.append(pieces(small, ROWS[r], COLS[c]))
        Y.append(lab[pick])
    print(f"level {level}: {len(X)} of {len(notes)} pictures used", flush=True)
    return np.concatenate(X), np.concatenate(Y).astype(int)


def exam(net, x, y):
    q = np.concatenate([net.run(even(x[i:i + 20000]).reshape(-1, x.shape[1] * x.shape[2]))[-1].argmax(1)
                        for i in range(0, len(x), 20000)])
    return " ".join(f"{NAMES[c]} {100 * (q[y == c] == c).mean():.0f}/{100 * (y[q == c] == c).mean() if (q == c).any() else 0:.0f}"
                    for c in range(len(NAMES)) if (y == c).any())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--hold", type=int, nargs="*", default=[])
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--each", type=int, default=150)
    a.add_argument("--out", default="eyes.npz")
    a = a.parse_args()
    rng = np.random.default_rng(0)
    levels = sorted(int(p.stem) for p in (HERE / "data").glob("*.npz") if p.stem.isdigit())
    with ProcessPoolExecutor(4) as pool:
        sets = dict(zip(levels, pool.map(spots, levels, [a.each] * len(levels))))
    X = np.concatenate([sets[n][0] for n in levels if n not in a.hold])
    Y = np.concatenate([sets[n][1] for n in levels if n not in a.hold])
    print("training spots", len(X), dict(zip(NAMES, np.bincount(Y, minlength=len(NAMES)).tolist())), flush=True)
    net, begin, k = Net(), time.time(), 0
    weight = np.ones(len(NAMES), np.float32)
    rare = np.nonzero(Y > 2)[0]
    while (gone := time.time() - begin) < a.seconds:
        i = np.r_[rng.integers(0, len(X), 440), rng.choice(rare, 72)]
        x = even(X[i])
        plain = (Y[i] < 3) & (rng.random(512) < 0.6)    # blocks and spikes come in any colour
        x[plain] = x[plain][:, rng.permutation(3)] * (-1 if rng.random() < 0.3 else 1)
        x += rng.normal(0, 0.1, x.shape).astype(np.float32)
        net.learn(x.reshape(512, -1), Y[i], weight, rate=1e-3 * max(1 - gone / a.seconds, 0.05))
        k += 1
    net.save(HERE / a.out)
    print(f"{k} steps. Found % / correct %:")
    for n in levels:
        print(f"  level {n}{' (never seen)' if n in a.hold else ''}: {exam(net, *sets[n])}")


if __name__ == "__main__":
    main()
