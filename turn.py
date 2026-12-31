"""Mirror portals: at some places the picture turns over into its mirror image.

The player then slides from the left side of the screen to the right one and runs to the left. This
notices it by following the player, and has every picture flipped back from then on, so that the
rest of the program always sees a level that runs to the right.
"""
import time

import cv2
import numpy as np

ME, SIDE = 469.5, 810.5         # the player's column (720p), and where it is in a mirrored picture
SHIFT = 10                      # columns beside its place that mean that the picture is turning
LONGEST = 0.9                   # seconds: it takes about half a second


def search(frame, row=None):
    """Column and row of the player between its usual place and the mirrored one, or None.

    row = where it was a moment ago, if that is known.
    """
    top = 0 if row is None else max(int(row) - 150, 0)
    p = frame[top:top + (720 if row is None else 300):2, 400:880:2, :3]
    # the same green as in play.Eyes, a little less strict because only every second dot is looked at
    green = cv2.inRange(p, (0, 236, 108), (28, 255, 142))
    if cv2.countNonZero(green) < 60:
        return None
    # its outline can be in pieces, and scenery may share the colour: a window just as big as the
    # player, placed where it covers the most, lies right on top of it
    near = cv2.boxFilter(green, cv2.CV_32F, (35, 35), normalize=False, borderType=cv2.BORDER_CONSTANT)
    most = near.max()
    if most < 60 * 255:
        return None
    rows, cols = np.nonzero(near > 0.99 * most)
    return 400.5 + 2 * cols.mean(), top + 0.5 + 2 * rows.mean()


def upright(half, col):
    """A half-size picture as it would be without the turn, or None while too little can be seen.

    Everything slides through the middle of the screen, so the player's column tells how far it is.
    """
    side = (col - 640) / (ME - 640)                     # 1 normal, -1 mirrored
    if abs(side) < 0.9:
        return None
    half = half if side > 0 else cv2.flip(half, 1)
    side = min(abs(side), 1.0)
    return cv2.warpAffine(half, np.float32([[side, 0, 320 * (1 - side)], [0, 1, 0]]), (640, 360), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


class Turn:
    """Follows the player through the turning picture."""

    def __init__(self, eyes):
        self.eyes = eyes
        eyes.mirror = False
        self.since = None               # when the picture began to turn, or was last all the way round
        self.changed = 0.0              # when pictures were last flipped the other way
        self.last = []                  # time and column of the last sightings
        self.flips = 0

    def see(self, t, spot):
        """spot = column and row of the player in the picture of time t, or None. True while it turns."""
        if t <= self.changed:                           # this picture was still taken the old way
            return True
        if spot is None:
            if self.since and t - self.last[-1][0] > 0.3:
                self.since = None                       # it is gone: it crashed
            return self.since is not None
        self.last = [v for v in self.last[-3:] if t - v[0] < 0.2] + [(t, spot[0])]
        off = [v[1] - ME for v in self.last]
        steps = [b - a for a, b in zip(off, off[1:])]
        if abs(spot[0] - SIDE) < SHIFT:
            self.since = self.since and t               # the next portal can turn it back at once
        if abs(spot[0] - SIDE) < SHIFT and len(steps) > 1 and max(map(abs, steps[-2:])) < 1.5:
            self.eyes.mirror = not self.eyes.mirror     # it has arrived on the other side
            self.changed, self.since, self.last = time.perf_counter(), None, []
            self.flips += 1
            return True
        if self.since is None:                          # it only slides to the right when the picture turns
            if off[-1] > SHIFT and len(steps) == 3 and min(steps) > 0 and sum(steps) > 4:
                self.since = t
        elif abs(off[-1]) < SHIFT / 2 or t - self.since > LONGEST:
            self.since = None
        return self.since is not None
