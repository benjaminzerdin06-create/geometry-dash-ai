"""Works out how high the camera is, from the pictures alone.

It follows how far the scenery moves up or down between two pictures, and corrects itself
whenever it sees the bright line of the floor or a ceiling, which sit on the 30-unit grid.
"""
import cv2
import numpy as np

REST = 514.7                    # the floor's row (720p) at the start of every level
TILE = 67.5                     # rows per 30 units
STEP = 24                       # units between compared pictures
A, B = 60, 620                  # columns compared, in the half-size picture
ME = (208, 262)                 # the player's columns: it falls while the scenery stands still
MOST = 70                       # half-size rows that the camera can move between compared pictures
EDGE = 40                       # rows at the top and bottom that are not looked for in the older picture
TOP, BOTTOM, SLOW = 200, 450, 10 # on foot the camera moves when the player is outside these rows
DOUBT = 100                     # rows that the plan and that rule may disagree
EMPTY = 0.002                   # with less scenery than this, a comparison says nothing
HARD = 150                      # weaker edges can be the background, which hardly moves with the level
STILL = 0.0004                  # how much a still camera is preferred when unsure


def outline(half):
    """Where brightness changes in a half-size picture; blocks have hard white edges."""
    grey = cv2.GaussianBlur(cv2.cvtColor(half[..., :3], cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1)) + np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), 300)
    e[e < 60] = 0               # the background only has soft edges
    return e


class Grid:
    """Finds where the level's 30-unit grid lies from the upright edges of its blocks."""

    def __init__(self):
        self.votes = np.zeros(60)

    def see(self, half, x):
        grey = cv2.cvtColor(half[20:255, 240:560, :3], cv2.COLOR_BGR2GRAY)
        edge = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), 300)
        edge[edge < 100] = 0
        at = x + (2 * np.arange(240, 560) + 1 - 469.5) / 2.25
        np.add.at(self.votes, ((at % 30) * 2).astype(int) % 60, edge.sum(0))

    def off(self, most=15):
        """How far x must move, at most, so that the blocks lie on the grid."""
        v = self.votes
        smooth = sum(w * np.roll(v, k) for k, w in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1)))
        moves = -(np.arange(60) / 2 + 0.25)
        moves[moves < -15] += 30
        smooth[np.abs(moves) > most] = -1
        return moves[smooth.argmax()]


class Camera:
    """Compares with a picture some way back: tiny errors between neighbouring pictures would add up."""

    def __init__(self):
        self.floor = self.base = REST       # base: the floor's row in the older picture
        self.old = None
        self.ground = 0             # pictures in a row that showed the ground
        self.wrong = []             # how far off recent lines were
        self.me = None              # the player's row and height in the older picture
        self.rule = (REST, None)    # the floor's row by the camera's own rule, and where that was
        self.stood = None           # since where the player stands still at the bottom of the screen
        self.blind = False          # nothing to see: the height comes from the planned jump

    def see(self, half, x, row=None, height=None):
        """Takes the next half-size picture and the player's position; returns the floor's row.

        row, height = where the player is in the picture and how high it should be by now. High up
        there can be nothing else in view, and then only those tell how far the camera moved.
        """
        me = None if row is None or height is None or np.isnan(row + height) else (row, height)
        self.blind = False
        soft = outline(half)
        new = np.where(soft < HARD, 0, soft)
        self.floor = self.base
        if self.old is not None:
            before, x0 = self.old
            dx = int(round((x - x0) * 2.25 / 2))
            cols = np.arange(A, B - max(dx, 0))
            # where there is little scenery, the player itself would be followed instead
            for c in (0, dx):
                cols = cols[(cols + c < ME[0]) | (cols + c >= ME[1])]
            now = new[EDGE:-EDGE, cols]
            much = (now > 0).mean() if now.size else 0
            self.blind = me is not None and self.me is not None and much < EMPTY
            if self.blind:
                self.floor += me[0] - self.me[0] + 2.25 * (me[1] - self.me[1])
                follow = self.rule[0]
                if self.rule[1] is not None:        # something unplanned may have happened
                    push = max(TOP - me[0], 0) - max(me[0] - BOTTOM, 0)
                    follow = max(follow + push * (1 - (1 - 1 / SLOW) ** ((x - self.rule[1]) / 5.19)), REST)
                    if abs(self.floor - follow) > DOUBT:
                        self.floor = follow
            elif dx >= 0 and len(cols) > 150 and much >= EMPTY:
                then = np.pad(before[:, cols + dx], ((MOST - EDGE,) * 2, (0, 0)))
                score = cv2.matchTemplate(then, now, cv2.TM_CCORR_NORMED)[:, 0]
                lag = np.arange(len(score)) - MOST
                score = score - STILL * np.abs(lag)
                k = int(score.argmax())
                if score[k] > 0.25:
                    part = 0.0
                    if 0 < k < len(score) - 1:
                        a, b, c = score[k - 1:k + 2]
                        part = 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
                    self.floor -= 2 * (lag[k] + np.clip(part, -0.5, 0.5))
        if self.old is None or x - self.old[1] >= STEP:
            self.old, self.me = (new, x), me
            self.correct(half, soft)
            self.base = self.floor
        # on foot the camera follows the player down until it rests, so who stands there is on the ground
        half = 9 if me is not None and me[1] < 12 else 15       # a small one is lower
        if me is None or abs(me[0] - (REST - half * 2.25)) > 3:
            self.stood = None
        elif self.stood is None or x < self.stood:
            self.stood = x
        elif x - self.stood > 47 and abs(self.floor - REST) > 25:
            self.floor = self.base = REST
            self.old, self.me, self.blind, self.wrong = (new, x), me, False, []
        self.rule = (follow if self.blind else self.floor, x)
        return self.floor

    def nudge(self, rows):
        self.base += rows

    def correct(self, half, soft):
        bright = (half[:, 150:490:3, :3].min(2) > 185).mean(1)
        rows = 2 * np.nonzero(bright > 0.42)[0] + 1.0
        # the ground itself: a line at the resting place with nothing drawn below it
        ground = np.abs(rows - REST) < 4
        below = soft[264:, 150:490]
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
