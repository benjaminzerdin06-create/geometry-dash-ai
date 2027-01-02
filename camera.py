"""Works out how high the camera is, from the pictures alone.

It follows how far the scenery moves up or down between two pictures, and corrects itself
whenever it sees the bright line of the floor or a ceiling, which sit on the 30-unit grid.
"""
import cv2
import numpy as np

from sim import BEGIN

REST = 514.7                    # the floor's row (720p) at the start of every level
FIRST = {0: REST, 2: 628}.get(int(BEGIN[0]), 697.5)     # where it is in a level that does not begin as a cube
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
SCENE = 0.1                     # how fast the background moves, compared with the level
UNSURE, CLEAR = 0.55, 0.9       # a comparison that fits worse is done again without the background; the second
                                # is for a camera that seems to stand still, because the background always does
THICK = 4                       # half-size rows that the line of a floor can be thick
FAST = 30                       # rows between compared pictures; when it should move further, it only looks near there
DRAG, LIMIT = 0.006, 0.15       # how much the camera's own rule counts when unsure, per half-size row and at most


def outline(half):
    """Where brightness changes in a half-size picture; blocks have hard white edges."""
    grey = cv2.GaussianBlur(cv2.cvtColor(half[..., :3], cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1)) + np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), 300)
    e[e < 60] = 0               # the background only has soft edges
    return e


def apart(new, old, dx):
    """Both outlines without what hardly moved while the level moved on by dx: that is the background.

    Long level lines go with it, if the camera stands still. The upright edges of blocks remain.
    """
    if dx < 4:                              # too close together to tell
        return new, old
    s, around = int(round(dx * SCENE)), np.ones((3, 3), np.uint8)
    there, here = cv2.dilate(old, around), cv2.dilate(new, around)
    a, b = new.copy(), old.copy()
    a[:, :new.shape[1] - s][there[:, s:] > 0] = 0
    b[:, s:][here[:, :new.shape[1] - s] > 0] = 0
    return a, b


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
        self.floor = self.base = FIRST      # base: the floor's row in the older picture
        self.old = None
        self.ground = 0             # pictures in a row that showed the ground
        self.wrong = []             # how far off recent lines were
        self.me = None              # the player's row and height in the older picture
        self.rule = (FIRST, None)    # the floor's row by the camera's own rule, and where that was
        self.way = 0.0              # how far the floor moved by that rule since the older picture
        self.last = None            # where the last picture was, and the player's row in it
        self.fast = False           # the camera should be moving fast
        self.gap = False            # the last pictures showed nothing because the picture turned around
        self.stood = None           # since where the player stands still at the bottom of the screen
        self.blind = False          # nothing to see: the height comes from the planned jump
        self.flip = False           # the player falls upwards: then the rows where the camera moves are turned over

    def push(self, row):
        """How far the floor has to move down the screen for a player in this row, by the camera's own rule."""
        top, bottom = (720 - BOTTOM, 720 - TOP) if self.flip else (TOP, BOTTOM)
        return max(top - row, 0) - max(row - bottom, 0)

    def see(self, half, x, row=None, height=None, clock=None):
        """Takes the next half-size picture and the player's position; returns the floor's row.

        row, height = where the player is in the picture and how high it should be by now. High up
        there can be nothing else in view, and then only those tell how far the camera moved.
        """
        me = None if row is None or height is None or np.isnan(row + height) else (row, height)
        self.blind = False
        u = x if clock is None else clock       # the same as x, unless the level scrolls faster or slower
        soft = outline(half)
        new = np.where(soft < HARD, 0, soft)
        self.floor = self.base
        # by its own rule the camera follows a player on foot, and rests in all other parts
        if me is None:
            self.last = None
        else:
            self.follow(u, me[0])
        ruled = max(self.base + self.way, REST) - self.base
        self.fast = abs(ruled) > FAST
        if (self.gap or self.fast) and self.old is not None:    # it may have moved far: compare around where it should be
            down = int(round(ruled / 2))
            old = np.roll(self.old[0], down, 0)
            if down > 0:
                old[:down] = 0
            elif down < 0:
                old[down:] = 0
            self.old, self.me = (old, self.old[1]), self.me and (self.me[0] + 2 * down, self.me[1])
            self.base, self.way, ruled = self.base + 2 * down, self.way - 2 * down, ruled - 2 * down
            self.floor = self.base
        self.gap = False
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
                    push = self.push(me[0])
                    follow = max(follow + push * (1 - (1 - 1 / SLOW) ** ((u - self.rule[1]) / 5.19)), REST)
                    if abs(self.floor - follow) > DOUBT:
                        self.floor = follow
            elif dx >= 0 and len(cols) > 150 and much >= EMPTY:
                score, lag = self.fits(new, before, cols, dx, ruled)
                k = int(score.argmax())
                still, blocks = abs(lag[k]) <= 1, True
                if (score[k] < UNSURE or still and score[k] < CLEAR) and dx >= 4:       # maybe that is the background
                    blocks = False
                    clean, old = apart(new, before, dx)
                    if (clean[EDGE:-EDGE, cols] > 0).mean() >= EMPTY / 2:
                        other, _ = self.fits(clean, old, cols, dx, ruled)
                        blocks = other.max() > 0.4
                        if other.max() > (min(score[k], max(other[k] + 0.15, 0.4)) if still else score[k]):
                            score, k = other, int(other.argmax())
                if not blocks and abs(lag[k]) <= 1 and abs(ruled) > 8:
                    self.floor += ruled         # only the background stands still
                elif score[k] > 0.25:
                    part = 0.0
                    if 0 < k < len(score) - 1:
                        a, b, c = score[k - 1:k + 2]
                        part = 0.5 * (a - c) / (a - 2 * b + c - 1e-9)
                    self.floor -= 2 * (lag[k] + np.clip(part, -0.5, 0.5))
                else:
                    self.floor += ruled
        if self.old is None or x - self.old[1] >= STEP:
            self.old, self.me = (new, x), me
            self.correct(half, soft)
            self.base, self.way = self.floor, 0.0
        # on foot the camera follows the player down until it rests, so who stands there is on the ground
        half = 9 if me is not None and me[1] < 12 else 15       # a small one is lower
        if me is None or abs(me[0] - (REST - half * 2.25)) > 3:
            self.stood = None
        elif self.stood is None or x < self.stood:
            self.stood = x
        elif x - self.stood > 47 and FIRST == REST and abs(self.floor - REST) > 25:
            self.floor = self.base = REST
            self.old, self.me, self.blind, self.wrong = (new, x), me, False, []
        self.rule = (follow if self.blind else self.floor, u)
        return self.floor

    def fits(self, new, old, cols, dx, ruled):
        """How well the new outline fits on the older one, for every move up or down."""
        then = np.pad(old[:, cols + dx], ((MOST - EDGE,) * 2, (0, 0)))
        score = cv2.matchTemplate(then, new[EDGE:-EDGE, cols], cv2.TM_CCORR_NORMED)[:, 0]
        lag = np.arange(len(score)) - MOST
        score = score - np.minimum(DRAG * np.abs(lag + ruled / 2), LIMIT)           # background moves too, a little
        if self.fast:
            score[np.abs(lag) > FAST * 0.7] = -1        # further away is only the background
        return score, lag

    def coast(self, x, row=None, height=None):
        """Instead of see() while the picture turns around and shows nothing: only the camera's rule is left."""
        if row is None or height is None or np.isnan(row + height):
            return self.floor                   # the next row fills this gap too
        self.follow(x, row)
        self.floor, self.gap = max(self.base + self.way, REST), True
        self.rule = (self.floor, x)
        return self.floor

    def ahead(self, x):
        """The floor's row at x, by the camera's own rule, if the player went on as in the last picture."""
        if self.last is None or x <= self.last[0]:
            return max(self.base + self.way, REST)
        push = self.push(self.last[1])
        return max(self.base + self.way + push * (1 - (1 - 1 / SLOW) ** ((x - self.last[0]) / 5.19)), REST)

    def follow(self, x, row):
        """Moves on to x by the camera's own rule."""
        if self.last is not None and x > self.last[0]:
            push = np.mean([self.push(r) for r in (self.last[1], row)])
            self.way += push * (1 - (1 - 1 / SLOW) ** ((x - self.last[0]) / 5.19))
        self.last = (x, row)

    def nudge(self, rows):
        self.base += rows

    def correct(self, half, soft):
        bright = (half[:, 150:490:3, :3].min(2) > 185).mean(1)
        line = bright > 0.42
        for a, b in zip(*np.nonzero(np.diff(np.r_[0, line, 0]))[0].reshape(-1, 2).T):
            if b - a > THICK:
                line[a:b] = False   # white scenery, not a line
        rows = 2 * np.nonzero(line)[0] + 1.0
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
