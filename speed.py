"""Levels can change how fast they scroll. Everything that plans counts in units of time instead of place:
one is what the level moves in the same time at the speed it began with.

So a map is squeezed where the level is faster and stretched where it is slower, and the player with it.
Without speed portals both are the same.
"""
import numpy as np

from levels import PORTAL
from sim import SPEED, SPEEDS


def table(boxes):
    """Boxes as rows of numbers, also when there are none."""
    b = np.asarray(boxes, np.float64)
    return b if b.ndim == 2 and b.shape[1] >= 7 else b.reshape(-1, 7)


def speedy(boxes):
    """Which of them are speed portals."""
    return (boxes[:, 0] == PORTAL) & (boxes[:, 5] >= 30) & (boxes[:, 5] < 50)


class Clock:
    """Turns places (x) into time units (u) and back. boxes = a map in places, with its speed portals."""

    def __init__(self, boxes=(), half=15.0):
        self.x, self.u, self.v = [0.0], [0.0], [SPEED]
        b = table(boxes)
        for q in b[speedy(b)]:
            at, v = max(q[1] - half, self.x[-1]), SPEEDS[int(q[5]) - 30]
            if v != self.v[-1]:
                self.u.append(self.to_u(at))
                self.x.append(at)
                self.v.append(v)
        self.same = len(self.x) == 1

    def _go(self, q, a, b, rate):
        i = np.maximum(np.searchsorted(a, q, side="right") - 1, 0)
        return np.asarray(b)[i] + (q - np.asarray(a)[i]) * rate[i]

    def to_u(self, x):
        return self._go(x, self.x, self.u, SPEED / np.asarray(self.v))

    def to_x(self, u):
        return self._go(u, self.u, self.x, np.asarray(self.v) / SPEED)

    def speed(self, u):
        """Units a second at time u."""
        return np.asarray(self.v)[np.maximum(np.searchsorted(self.u, u, side="right") - 1, 0)]

    def boxes(self, b):
        """A map in time units. Its speed portals reach from the bottom to the top, so that no one misses them."""
        b = table(b)
        fast = speedy(b)
        if self.same:
            return self._kept(b, ~fast) if fast.any() else b
        out = self._kept(b, ~fast)
        if not len(out):
            return out
        first, last = self.to_x(out[0, 1]) - 400, out[:, 3].max() + 400
        across = [1, 3] if b.shape[1] == 7 else [1, 3, 7, 8]
        out[:, across] = self.to_u(out[:, across])
        tall = np.zeros((0, b.shape[1]))
        for x, u, v in zip(self.x[1:], self.u[1:], self.v[1:]):
            if first <= x <= last:
                row = (PORTAL, u, -1e4, u + 30, 1e4, 30 + int(np.abs(SPEEDS - v).argmin()), 0, -1e9, 1e9, len(out) + len(tall))
                tall = np.vstack([tall, row[:b.shape[1]]])
        out = np.vstack([out, tall])
        return self._kept(out, np.argsort(out[:, 1], kind="stable"))

    @staticmethod
    def _kept(b, which):
        """Some of the boxes, or all in another order. Their last column has the number of another box: that stays right."""
        out = b[which].copy()
        if b.shape[1] > 9:
            new = np.zeros(len(b))
            new[np.arange(len(b))[which]] = np.arange(len(out))
            out[:, 9] = new[out[:, 9].astype(int)]
        return out


class Found(Clock):
    """The speed changes that the eyes found so far, in memory that all programs share.

    table = rows of place, speed and whether the player has passed it: then it stays as it is.
    """

    def __init__(self, table):
        self.table, self.old = table, None
        self.look()

    def look(self):
        """Takes over what another program has found."""
        new = self.table[self.table[:, 1] > 0].copy()
        if self.old is not None and len(new) == len(self.old) and (new == self.old).all():
            return self
        self.old = new
        super().__init__()
        for x, v, _ in new[np.argsort(new[:, 0])]:
            if v != self.v[-1]:
                self.u.append(float(self.to_u(x)))
                self.x.append(float(x))
                self.v.append(float(v))
        self.same = len(self.x) == 1
        return self

    def update(self, boxes, x):
        """boxes = the map around the player in places, x = the player's place."""
        new = self.table.copy()
        new[new[:, 2] == 0] = 0
        b = boxes[speedy(boxes)]
        for q in b[b[:, 1] > x - 60]:
            at, v = q[1] - 15, SPEEDS[int(q[5]) - 30]
            if (abs(new[new[:, 1] > 0, 0] - at) < 60).any():        # one of several, or already passed
                continue
            free = np.nonzero(new[:, 1] == 0)[0]
            if len(free):
                new[free[0]] = at, v, 0
        new[(new[:, 1] > 0) & (new[:, 0] < x - 20), 2] = 1
        if (new != self.table).any():
            self.table[:] = new
        return self.look()
