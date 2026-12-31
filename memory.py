"""The second AI's memory of a level: what it saw in many pictures, joined into one map."""
import cv2
import numpy as np

from levels import HAZARD, ORB, PAD, PORTAL, SOLID
from see import COLS, H, PLAYER, ROWS, UNIT, patches, shrink

CELL = 5                        # units per map square
HIGH = 160                      # squares above the floor that are remembered (800 units)
R0, C0 = [v.ravel() for v in np.meshgrid(ROWS, COLS, indexing="ij")]


class Map:
    def __init__(self, length):
        self.sum = np.zeros((HIGH, int(length // CELL) + 200, 6), np.float32)
        self.seen = np.zeros(self.sum.shape[:2], np.float32)

    def add(self, net, picture, x, floor):
        """Adds what a picture shows. x = player's position, floor = the floor's row in 720p."""
        ux = x + (C0 + 0.5 - PLAYER) / UNIT
        uy = (floor * H / 720 - R0 - 0.5) / UNIT
        use = (uy > 0) & (uy < HIGH * CELL) & (ux > 0) & (abs(ux - x) > 25)   # not the player itself
        z = net.run(patches(shrink(picture), R0[use], C0[use]))[-1]
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p = np.log(p / p.sum(1, keepdims=True) + 0.02)
        r, c = (uy[use] // CELL).astype(int), (ux[use] // CELL).astype(int)
        np.add.at(self.sum, (r, c), p)
        np.add.at(self.seen, (r, c), 1)

    def labels(self):
        """0 empty, 1 solid, 2 hazard, 3 portal, 4 pad, 5 orb for every square."""
        lab = self.sum.argmax(2)
        lab[self.seen == 0] = 0
        return lab

    def boxes(self):
        """The map as hitboxes for the planner (portals, pads and orbs without their kind)."""
        lab, rows = self.labels(), []
        solid = (lab == 1).astype(np.uint8)
        solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for c in range(solid.shape[1]):                 # stack equal columns into wide boxes
            runs = np.nonzero(np.diff(np.r_[0, solid[:, c], 0].astype(int)))[0].reshape(-1, 2)
            for a, b in runs:
                if b - a < 2:
                    continue
                lo, hi = [snap(v * CELL) for v in (a, b)]
                last = open_boxes.get((lo, hi)) if (open_boxes := getattr(self, "_open", None)) else None
                if last is not None and last[3] == c * CELL:
                    last[3] += CELL
                else:
                    last = [SOLID, c * CELL, lo, (c + 1) * CELL, hi, 0, (lo + hi) / 2]
                    rows.append(last)
                    if open_boxes is None:
                        self._open = {}
                    self._open[(lo, hi)] = last
        self._open = None
        for kind, label, w, h in ((HAZARD, 2, 6, 12), (PORTAL, 3, 34, 86), (PAD, 4, 25, 5), (ORB, 5, 36, 36)):
            n, _, stat, mid = cv2.connectedComponentsWithStats((lab == label).astype(np.uint8), connectivity=8)
            for (l, d, ww, hh, area), (cx, cy) in zip(stat[1:], mid[1:]):
                if area < 3:
                    continue
                if kind == HAZARD:                      # keep its shape, less the margin it was taught with
                    l, r, d, u = l * CELL + 3, (l + ww) * CELL - 3, d * CELL + 2, (d + hh) * CELL - 2
                else:
                    cx, cy = (cx + 0.5) * CELL, (cy + 0.5) * CELL
                    l, r, d, u = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
                rows.append([kind, l, d, r, u, 0, (d + u) / 2])
        rows.sort(key=lambda q: q[1])
        return np.array(rows, np.float64).reshape(-1, 7)


def snap(v):
    """Blocks sit on a grid of 30, so nearly right edges are put on it."""
    near = round(v / 30) * 30
    return near if abs(v - near) <= 5 else v
