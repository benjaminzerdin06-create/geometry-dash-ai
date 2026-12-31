"""Works out how high the camera is, from the pictures alone.

It follows how far the scenery moves up or down between two pictures, and corrects itself
whenever it sees the bright line of the floor or a ceiling, which sit on the 30-unit grid.
"""
import cv2
import numpy as np

REST = 514.7                    # the floor's row (720p) at the start of every level
TILE = 67.5                     # rows per 30 units
A, B = 130, 620                 # columns compared, in the half-size picture


def outline(half):
    """Where brightness changes in a half-size picture; blocks have hard white edges."""
    grey = cv2.GaussianBlur(cv2.cvtColor(half[..., :3], cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1)) + np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), 300)
    e[e < 60] = 0               # the background only has soft edges
    return e


class Camera:
    def __init__(self):
        self.floor = REST
        self.old = None
        self.ground = 0             # pictures in a row that showed the ground
        self.wrong = []             # how far off recent lines were

    def see(self, half, x):
        """Takes the next half-size picture and the player's position; returns the floor's row."""
        new = outline(half)
        if self.old is not None:
            before, x0 = self.old
            dx = int(round((x - x0) * 2.25 / 2))
            width = B - A - dx
            if width > 150:
                now, then = new[70:290, A:A + width], before[:, A + dx:B]
                score = cv2.matchTemplate(then, now, cv2.TM_CCORR_NORMED)[:, 0]     # shifts -70..70
                lag = np.arange(len(score)) - 70
                score = score - 0.0004 * np.abs(lag)    # prefer a still camera when unsure
                k = int(score.argmax())
                if score[k] > 0.25:
                    part = 0.0
                    if 0 < k < len(score) - 1:
                        a, b, c = score[k - 1:k + 2]
                        part = 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
                    self.floor -= 2 * (lag[k] + np.clip(part, -0.5, 0.5))
        self.old = (new, x)
        self.correct(half)
        return self.floor

    def correct(self, half):
        bright = (half[:, 150:490:3, :3].min(2) > 185).mean(1)
        rows = 2 * np.nonzero(bright > 0.42)[0] + 1.0
        # the ground itself: a line at the resting place with nothing drawn below it
        ground = np.abs(rows - REST) < 4
        below = self.old[0][264:, 150:490]
        self.ground = self.ground + 1 if ground.any() and (below > 0).mean() < 0.02 else 0
        if self.ground >= 3:
            self.floor = REST
            self.wrong = []
            return
        if not len(rows):
            return
        off = (rows - self.floor + TILE / 2) % TILE - TILE / 2
        best = off[np.abs(off).argmin()]
        if abs(best) < 10:
            self.floor += 0.5 * best
            self.wrong = []
        else:                       # the lines keep disagreeing in the same way: trust them
            self.wrong = (self.wrong + [best])[-5:]
            if len(self.wrong) == 5 and np.ptp(self.wrong) < 6:
                self.floor += float(np.median(self.wrong))
                self.wrong = []
