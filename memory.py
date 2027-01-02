"""The second AI's memory of a level: what it saw in many pictures, joined into one map."""
import cv2
import numpy as np

from levels import COIN, HAZARD, ORB, PAD, PORTAL, SOLID
from see import COLS, H, KINDS, NAMES, PLAYER, ROWS, UNIT, patches, shrink

CELL = 5                        # units per map square
HIGH = 264                      # squares above the floor that are remembered (1320 units)
SURE = 0.95                     # share of a column that must be solid to move a block off the grid
LIFTS = np.arange(-15, 16)      # squares that the height may be wrong when it is compared with the map
EDGES = ((COLS[:-1] + COLS[1:] + 1) / 2 - PLAYER) / UNIT       # the lines between spots, in units from the player
OF = {kind: [k for k, v in KINDS.items() if v[0] == kind] for kind in (HAZARD, PORTAL, PAD, ORB, COIN)}      # the labels of every kind
SPEEDY = [k for k in OF[PORTAL] if KINDS[k][1] >= 30]       # the labels of those
GROUPS = [[k for k in OF[PORTAL] if KINDS[k][1] // 10 == g] for g in range(4)]          # portals: way of moving, gravity, size, speed
R0, C0 = [v.ravel() for v in np.meshgrid(ROWS, COLS, indexing="ij")]


def gate(left, cx, cy, action, wide, high):
    """The box of a portal around cx, cy that covers wide x high squares on the map."""
    w, h = ((34, 86), (25, 75), (31, 90))[int(action) // 10] if action < 30 else ((35, 44), (33, 56), (51, 56), (65, 56), (69, 56))[int(action) - 30]  # way of moving, gravity, size; speed
    if wide > high:                                     # it lies on its side
        w, h = h, w
        if wide * CELL < w - 10:                        # its right part is not in view yet
            cx = left + w / 2
        middle = cx // 30 * 30 + 15             # those stand in the middle of a tile
        if abs(cx - middle) < 11:
            cx = middle
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


class Map:
    begin = 0                   # where this map starts, in units
    speedy = False
    clock = None                # the speed changes of the level: then everything outside counts in time units, see speed.py

    def __init__(self, length, store=None):
        """store: arrays to use, when several programs share one map."""
        if store is None:
            store = (np.zeros((HIGH, int(length // CELL) + 200, len(NAMES)), np.float32),
                     np.zeros((HIGH, int(length // CELL) + 200), np.float32))
        self.sum, self.seen = store

    def part(self, begin, end):
        """Only the stretch from begin to end, which is much faster to turn into hitboxes."""
        if self.clock:
            begin, end = self.clock.look().to_x(begin), self.clock.to_x(end)
        a, b = max(int(begin // 30) * 30 // CELL, 0), int(end // CELL) + 1
        small = Map(0, (self.sum[:, a:b], self.seen[:, a:b]))
        small.begin, small.clock = a * CELL, self.clock
        return small

    def near(self, begin, end):
        """The boxes between two places, whatever the speed."""
        clock, self.clock = self.clock, None
        small = self.part(max(begin, 0), end)
        self.clock = clock
        return small.boxes()

    def lift(self, p, ux, uy):
        """How many units too low the height is, judged by what this map already knows about the place.

        p = labels of spots at ux, uy. Moves the picture up and down over the map and looks where
        blocks and spikes fall on blocks and spikes. 0 unless another height fits better. A small
        difference is enough: pictures at a wrong height would soon spoil what the map knows.
        """
        here = p[:, 1] + p[:, 2]
        if here.sum() < 40:                     # hardly anything to compare
            return 0
        c = (ux // CELL).astype(int)
        a, b = c.min(), c.max() + 1
        seen = self.seen[:, a:b]
        known = np.exp(self.sum[:, a:b] / np.maximum(seen, 1)[..., None])
        known = (known[..., 1] + known[..., 2]) / known.sum(2)
        fit = np.full(len(LIFTS), -1.0)
        r0, c = (uy // CELL).astype(int), c - a
        for i, q in enumerate(LIFTS):
            r = r0 + q
            g = (r >= 0) & (r < HIGH)
            g[g] = seen[r[g], c[g]] >= 2
            if g.sum() >= 300:
                s, k = here[g], known[r[g], c[g]]
                fit[i] = 1 - np.abs(s - k).sum() / (s.sum() + k.sum() + 1e-6)
        i = int(fit.argmax())
        apart = fit[abs(LIFTS - LIFTS[i]) >= 3].max()
        if abs(LIFTS[i]) < 2 or fit[i] < 0.5 or fit[i] < fit[len(LIFTS) // 2] + 0.05 or fit[i] < apart + 0.02:
            return 0
        return int(LIFTS[i]) * CELL

    def add(self, net, picture, x, floor, turn=None, y=None):
        """Adds what a picture shows. x = player's position, floor = the floor's row in 720p, y = its height.

        Returns where the sides of blocks are, see wave(), and how many units too low the height
        seems to be. A picture at the wrong height is not added.
        """
        ux = x + (C0 + 0.5 - PLAYER) / UNIT
        uy = (floor * H / 720 - R0 - 0.5) / UNIT
        grid, off = (0j, 0.0), 0
        use = (uy > 0) & (uy < HIGH * CELL) & (ux > 0) & ((abs(ux - x) > 25) | (abs(uy - (np.nan if y is None else y)) > 32))    # not the player itself
        if hasattr(net, "scan"):        # the big network on the graphics card sees the whole picture at once
            p = np.exp(net.scan(picture))
            grid = wave(p[:, 1].reshape(len(ROWS), -1), x)
            p = p[use]
            off = self.lift(p, ux[use], uy[use])
            if off:
                return *grid, off
        elif turn is not None:          # to be quick: every second spot, and only ahead
            use &= (ux > x + 25) & ((R0 // 2 + C0 // 2 + turn) % 2 == 0)
        if not hasattr(net, "scan"):
            z = net.run(patches(shrink(picture), R0[use], C0[use]))[-1]
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
        p = np.log(p / p.sum(1, keepdims=True) + 0.02)
        r, c = (uy[use] // CELL).astype(int), (ux[use] // CELL).astype(int)
        self.speedy = bool((p[:, SPEEDY].max() if len(p) else -9) > -0.5)      # is there something that changes the speed?
        np.add.at(self.sum, (r, c), p)
        np.add.at(self.seen, (r, c), 1)
        return *grid, off

    def range(self, end, wide=30.0):
        """How low and how high every column of the level, wide units each, was ever seen until end."""
        last, end = end, self.clock.to_x(end) if self.clock else end
        out = np.tile([-1e9, 1e9], (int(end // wide) + 2, 1))       # nothing is said about what is further ahead
        rows, cols = self.seen.any(1).nonzero()[0], int(wide // CELL)
        first = int(np.ceil(self.begin / wide))
        part = self.seen[:rows.max() + 1 if len(rows) else 1] > 0
        at = int(round((first * wide - self.begin) / CELL))
        n = min((part.shape[1] - at) // cols, len(out) - first)
        if n > 0:
            part = part[:, at:at + n * cols].reshape(len(part), n, cols).any(2)
            some = part.any(0)
            low, high = part.argmax(0) * CELL, (len(part) - part[::-1].argmax(0)) * CELL
            out[first:first + n][some] = np.column_stack([np.where(low <= CELL, -1e9, low), high])[some]
        if self.clock and not self.clock.same:
            at = self.clock.to_x((np.arange(int(last // wide) + 2) + 0.5) * wide)
            out = out[np.minimum((at // wide).astype(int), len(out) - 1)]
        return out

    def labels(self):
        """The label from see.NAMES for every square."""
        lab = self.sum.argmax(2)
        lab[self.seen == 0] = 0
        return lab

    def boxes(self, sure=False):
        """The map as hitboxes for the planner. sure = leave out what might be a mistake."""
        used = np.nonzero(self.seen.any(1))[0]          # most levels stay low: leave out what was never seen
        high = min((used[-1] // 12 + 2) * 12, HIGH) if len(used) else 24
        low = Map(0, (self.sum[:high], self.seen[:high]))
        low.begin = self.begin
        out = low.hitboxes(sure, high)
        return self.clock.boxes(out) if self.clock else out

    def hitboxes(self, sure, high):
        lab, rows = self.labels(), []
        solid = cv2.medianBlur((lab == 1).astype(np.uint8), 3)
        # most blocks fill whole tiles of a 30-unit grid
        n = 30 // CELL
        big = solid[:high // n * n, :solid.shape[1] // n * n]
        tiles = big.reshape(high // n, n, -1, n).mean(3)
        full = (tiles.mean(1) > 0.6) & (tiles[:, :2].mean(1) > 0.4) & (tiles[:, -2:].mean(1) > 0.4)
        cover = np.zeros_like(solid)
        for r in range(len(full)):
            for l, e in runs(full[r]):
                a, b = sides(big[r * n:(r + 1) * n].mean(0), l * n, e * n, n)
                rows.append([SOLID, a * CELL, r * 30, b * CELL, r * 30 + 30, 0, r * 30 + 15])
                cover[r * n:(r + 1) * n, a:b] = 1
        # bricks that break: whole tiles as well
        loose = (lab == NAMES.index("brick"))[:high // n * n, :solid.shape[1] // n * n].reshape(high // n, n, -1, n).mean((1, 3))
        rows += [[SOLID, c * 30, r * 30, c * 30 + 30, r * 30 + 30, 1, r * 30 + 15] for r, c in zip(*np.nonzero(loose > 0.45)) if not full[r, c]]
        # what is left over: thin platforms and blocks that are off the grid
        # a thin slab on top of a full block: it is 14 units high
        for r in range(len(full) - 1):
            on = full[r] & ~full[r + 1] & (tiles[r + 1, :2].mean(0) > 0.6)
            for l, e in runs(on):
                rows.append([SOLID, l * 30, r * 30 + 30, e * 30, r * 30 + 44, 0, r * 30 + 37])
        cover = cv2.dilate(cover, np.ones((3, 3), np.uint8))
        left = (solid & (1 - cover)).astype(np.uint8)
        _, which, stat, _ = cv2.connectedComponentsWithStats(left, connectivity=4)
        for j, (l, d, ww, hh, area) in enumerate(stat[1:], 1):
            if area < (12 if sure else 6) or ww < 3 or hh < 2:
                continue
            part = which[d:d + hh, l:l + ww] == j
            if part.mean() > 0.7:               # one plain box, without its rough edges
                rs, cs = np.nonzero(part.mean(1) > 0.5)[0], np.nonzero(part.mean(0) > 0.5)[0]
                a, b = tile(l + cs[0], l + cs[-1] + 1, n) if len(rs) <= 4 else (l + cs[0], l + cs[-1] + 1)
                rows.append([SOLID, *[v * CELL for v in (a, d + rs[0], b, d + rs[-1] + 1)], 0, 0])
                continue
            for r in range(0 if sure else hh):
                for u, e in runs(part[r]):
                    if e - u >= 3:
                        rows.append([SOLID, (l + u) * CELL, (d + r) * CELL, (l + e) * CELL, (d + r + 1) * CELL, 0, 0])
        votes = self.sum.copy()
        for kind, w, h, least in ((HAZARD, 6, 12, 3), (PORTAL, 34, 86, 20), (PAD, 25, 5, 6), (ORB, 36, 36, 22), (COIN, 30, 30, 14)):
            names = OF[kind]
            some = np.isin(lab, names).astype(np.uint8)
            if kind != HAZARD:                          # join the parts of one object
                some = cv2.morphologyEx(some, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
            if kind == HAZARD:                          # a small spike is often seen only faintly, apart from its middle
                share = np.exp(self.sum[..., HAZARD + 1] / np.maximum(self.seen, 1)) if not sure else None
                if share is not None:
                    some = faint(some, share, lab)
            n, which, stat, mid = cv2.connectedComponentsWithStats(some, connectivity=8)
            for j, ((l, d, ww, hh, area), (cx, cy)) in enumerate(zip(stat[1:], mid[1:]), 1):
                if area < least * (2 if sure and kind != PAD else 1) or (sure and kind == HAZARD and min(ww, hh) < 2):
                    continue
                if kind == HAZARD and hh * CELL <= 30 and d and d + hh < high and min(
                        (lab[d - 1, l:l + ww] == 1).mean(), (lab[d + hh, l:l + ww] == 1).mean()) > 0.6:
                    continue                            # a speck inside a block
                if kind in (PAD, ORB):                  # several side by side look like one wide thing
                    many = max(round((ww * CELL - w) / 30) + 1, 1)
                    if many > 1:
                        part = which[d:d + hh, l:l + ww] == j
                        for a, b in zip(np.arange(many) * ww // many, (np.arange(many) + 1) * ww // many):
                            y, x = np.nonzero(part[:, a:b])
                            if not len(x):
                                continue
                            action = KINDS[names[int(votes[d + y, l + a + x].sum(0)[names].argmax())]][1]
                            cx, cy = (l + (a + b) / 2) * CELL, (d + y.mean() + 0.5) * CELL
                            q = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                            q = settle(*q) if kind == PAD else q
                            rows.append([kind, *q, action, (q[1] + q[3]) / 2])
                        continue
                part = which[d:d + hh, l:l + ww] == j
                here, all_of = votes[d:d + hh, l:l + ww][part], []
                best = names[int(here.sum(0)[names].argmax())]
                action = KINDS[best][1]
                if kind == PORTAL:              # one that changes the way of moving, one for gravity and one for size can be in one place
                    names_here = np.where(part, lab[d:d + hh, l:l + ww], 0)
                    of = np.bincount(names_here.ravel(), minlength=len(NAMES))
                    for group in GROUPS:
                        other = best if best in group else max(group, key=lambda v: of[v])
                        if other == best or min(of[other], of[best]) >= max(0.15 * area, 10):
                            all_of.append(other)
                if kind == HAZARD and ww * CELL <= 25 and hh * CELL <= 30:      # one spike
                    cx, cy = (cx + 0.5) * CELL, (cy + 0.5) * CELL
                    tall = 6 if hh * CELL > 12 else 3
                    l, r, d, u = cx - 4, cx + 4, cy - tall, cy + tall
                    mx, my = cx // 30 * 30 + 15, cy // 30 * 30 + 15
                    if tall == 6 and abs(cx - mx) < 6 and abs(cy - my) < 6:     # most stand in the middle of a tile
                        l, r, d, u = mx - 3, mx + 3, my - 6, my + 6
                elif kind == HAZARD and ww * CELL > 25 and hh * CELL > 30:      # a saw blade, or several things: follow the shape
                    for a in range(0, ww, 2):
                        b = min(a + 2, ww)
                        for u, e in runs(part[:, a:b].any(1)):
                            x0, x1, y0, y1 = (l + a) * CELL, (l + b) * CELL, (d + u) * CELL + 2, (d + e) * CELL - 2
                            x0, x1 = x0 + 3 * (a == 0), x1 - 3 * (b == ww)
                            if y1 > y0 and x1 > x0:
                                rows.append([HAZARD, x0, y0, x1, y1, 0, (y0 + y1) / 2])
                    continue
                elif kind == HAZARD:                    # a row of spikes, less the margin it was taught with
                    l, r, d, u = l * CELL + 3, (l + ww) * CELL - 3, d * CELL + 2, (d + hh) * CELL - 2
                else:
                    cx, cy = (cx + 0.5) * CELL, (cy + 0.5) * CELL
                    if kind == PORTAL:
                        for other in all_of:
                            a, x, y, w, h, act = l, cx, cy, ww, hh, KINDS[other][1]
                            if len(all_of) > 1:         # side by side: each has its own place
                                y1, x1 = np.nonzero(names_here == other)
                                own = (l + (x1.min() + x1.max() + 1) / 2) * CELL
                                if abs(own - cx) > 12 and np.ptp(y1) > 9:
                                    a, x, y = l + x1.min(), own, (d + (y1.min() + y1.max() + 1) / 2) * CELL
                                    w, h = np.ptp(x1) + 1, np.ptp(y1) + 1
                            many = max(round(h * CELL / 95), 1) if w * CELL < 70 else 1     # several on top of each other
                            for i in range(many):
                                at = y + ((i + 0.5) / many - 0.5) * h * CELL if many > 1 else y
                                rows.append([kind, *gate(a * CELL, x, at, act, w, h / many), act, at])
                        continue
                    l, r, d, u = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
                    if kind == PAD:
                        l, d, r, u = settle(l, d, r, u)
                rows.append([kind, l, d, r, u, action, (d + u) / 2])
        blocks = np.array([q for q in rows if q[0] == SOLID], np.float64).reshape(-1, 7)
        for q in rows:
            if q[0] == PAD:
                q[1:5] = seat(*q[1:5], blocks)
        # a floor that was off the screen, or might have spikes, counts as deadly
        p = np.exp(self.sum[:2] / np.maximum(self.seen[:2], 1)[..., None])
        risky = (self.seen[:2].sum(0) == 0) | (p[..., 2].max(0) > (0.45 if sure else 0.25))
        risky &= np.arange(len(risky)) * CELL + self.begin > 300
        for u, e in runs(risky):
            rows.append([HAZARD, u * CELL + 3, 0, max(e * CELL - 3, u * CELL + 4), 6, 0, 3])
        # the planner only looks at boxes that begin near the player, so cut up wide ones
        wide = [q[3] - q[1] > 60 and q[0] != PORTAL for q in rows]
        rows = [[q[0], l, q[2], min(l + 60, q[3]), *q[4:]] if cut else q
                for q, cut in zip(rows, wide) for l in (np.arange(q[1], q[3], 60) if cut else [q[1]])]
        rows.sort(key=lambda q: q[1])
        out = np.array(rows, np.float64).reshape(-1, 7)
        out[:, [1, 3]] += self.begin
        return out


def tile(a, b, n):
    """A thin platform from a to b looks shorter than it is. Gives it its whole tiles, n squares each.

    Only when it lies inside them with the missing part on one or both sides: one off the grid stays.
    """
    l, r = a // n * n, -(-b // n) * n
    return (l, r) if b - a >= n // 2 and (r - l) - (b - a) <= (n // 2 if r - l == n else 2) else (a, b)


def faint(some, share, lab):
    """Adds the squares around a tiny spot of a spike that might belong to it too.

    some = where spikes are; share = how much every square looks like one; lab = its label.
    """
    _, which, stat, _ = cv2.connectedComponentsWithStats(some, connectivity=8)
    for j, (l, d, ww, hh, area) in enumerate(stat[1:], 1):
        if area >= 3:
            continue
        a, b, l0, r0 = max(d - 1, 0), d + hh + 1, max(l - 1, 0), l + ww + 1
        more = (share[a:b, l0:r0] > 0.18) & (lab[a:b, l0:r0] == 0) & (some[a:b, l0:r0] == 0)
        if area + more.sum() >= 5:
            some[a:b, l0:r0][more] = 1
    return some


def sides(line, a, b, n):
    """Where a row of blocks really begins and ends, if that is clearly not on the grid.

    line = how much of every column is solid; a, b = the sides by the grid; n = squares per tile.
    """
    yes, no = line > SURE, line < 1 - SURE
    l, r = a, b
    if not no[a]:
        while l > max(a - n, 0) and yes[l - 1]:
            l -= 1
    else:
        while l < a + n // 2 and no[l]:
            l += 1
    if not no[b - 1]:
        while r < min(b + n, len(line)) and yes[r]:
            r += 1
    else:
        while r > b - n // 2 and no[r - 1]:
            r -= 1
    return (l if abs(l - a) > 1 else a), (r if abs(r - b) > 1 else b)


def settle(l, d, r, u):
    """Puts a jump pad where pads usually are: in the middle of a tile, on its floor or ceiling."""
    x, y = (l + r) / 2, (d + u) / 2
    mx, my = x // 30 * 30 + 15, round(y / 30) * 30
    if abs(x - mx) < 7:
        l, r = mx - 12.5, mx + 12.5
    if abs(y - my) < 11:
        d, u = (my, my + 4) if y >= my else (my - 4, my)
    return l, d, r, u


def seat(l, d, r, u, solid):
    """Moves a jump pad out of a block, to the side of it that it lies on or hangs under.

    Blocks need not be on the grid. Inside of one, nothing would ever touch the pad. solid = boxes of blocks.
    """
    b = solid[(solid[:, 1] < r - 8) & (solid[:, 3] > l + 8) & (solid[:, 2] < u - 0.5) & (solid[:, 4] > d + 0.5)]
    if len(b):
        moves = np.r_[b[:, 4] - d, (b[:, 2] - u)[b[:, 2] > 5]]      # nothing hangs under the ground
        move = moves[abs(moves).argmin()]
        if abs(move) < 11:
            d, u = d + move, u + move
    return l, d, r, u


def wave(solid, x):
    """Where the sides of blocks are on the 30-unit grid that levels are built on.

    Returns a sum of arrows, one turn per 30 units, and how many sides there were. If all sides
    are on the grid the arrows point the same way, and their angle is the mistake in x.
    """
    side = np.abs(np.diff(solid, axis=1))
    side[side < 0.3] = 0
    side[:, abs(EDGES) < 30] = 0                    # not the player itself
    return (side * np.exp(2j * np.pi * (x + EDGES) / 30)).sum(), side.sum()


def runs(line):
    """Start and end of every unbroken run of True."""
    return np.nonzero(np.diff(np.r_[0, np.asarray(line, int), 0]))[0].reshape(-1, 2)
