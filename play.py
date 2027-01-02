"""Plays a planned route in the real game, watching the screen to stay in time.

    python play.py LEVEL [--attempts N] [--seconds S] [--delay MS] [--log FILE]

Open the level first, with the game in a 1280x720 window. F8 stops the bot, and so
does switching to another window. It only looks at the screen and presses Space.
"""
import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np
import win32gui

from levels import HAZARD, SOLID, Level
from sim import FRAME, HZ, SHIP, SPEED, SPREAD, plan, steer, thrust, trace

u32 = ctypes.windll.user32
TITLE = "Geometry Dash"
W, H = 1280, 720
PX = H / 320                    # pixels per unit
PLAYER = 469.5                  # the player's screen x
FLOOR_ROW = 514.7               # the floor's screen row while the camera is low
VK_F8 = 0x77
TURN = 0.7                      # seconds a mirror portal takes to flip the picture


PICTURES = []


class Stop(Exception):
    pass


class Eyes(threading.Thread):
    """Grabs a strip of the window over and over and keeps the newest reading."""

    def __init__(self, left, top, finder=None):
        super().__init__(daemon=True)
        self.finder = finder             # the network of spot.py, or the colours below
        self.area = {"left": left, "top": top, "width": W, "height": H}
        self.on = True
        self.now = (0.0, None, None)     # time, player row, spike centre column
        self.both = (0.0, None, None)    # time and both players' rows
        self.count = 0
        self.second = None               # the second player's row, if there are two
        self.small = False               # the plan says that the player is a small one now
        self.ufo = self.flip = False     # and that it is a UFO, and that it is upside down
        self.at = (0.0, 0.0)             # when and in which row the player was last seen
        self.frame = None
        self.still = 0.0                 # how long the picture has not been scrolling
        self.old = None
        self.mirror = False              # the level is shown as its mirror image
        self.turning = False             # the picture is flipping over right now

    def run(self):
        with mss.MSS() as m:
            while self.on:
                t = time.perf_counter()
                f = np.frombuffer(m.grab(self.area).bgra, np.uint8).reshape(H, W, 4)
                if self.mirror:
                    f = f[:, ::-1]
                self.frame = f
                self.watch(t, f)
                row = self.player(f)
                self.both = (t, row, self.second)
                self.now = (t, row, self.spike(f))
                self.count += 1

    def watch(self, t, f):
        """After a crash the level stops scrolling, whatever its colours are."""
        small = f[::12, ::12, :3].astype(np.int16)
        if self.old is None:
            self.old = (t, small)
        elif t - self.old[0] > 0.05:
            moved = (abs(small - self.old[1]).max(2) > 8).mean()
            self.still = self.still + t - self.old[0] if moved < 0.025 and small.mean() > 25 else 0.0
            self.old = (t, small)

    def player(self, f):
        """The player's row, or None. Of several green things it takes the one closest to where it just was."""
        if self.finder:
            (row, self.second), _ = self.finder(f)
            return row
        found, now = self.saucer(f) if self.ufo else self.greens(f), time.perf_counter()
        if not found:
            return None
        if now - self.at[0] > 0.15:
            row = max(found)[1]
        else:                       # a whole player close by is better than a part of it that is even closer
            row = min(found, key=lambda v: (abs(v[1] - self.at[1]) > 45, v[2], abs(v[1] - self.at[1])))[1]
        self.at = now, row
        return row

    def saucer(self, f):
        """The same for a UFO. Its green parts are hard to tell from a green background, but it has a wide cyan band."""
        p, size = f[:, 426:514].astype(np.int16), 0.6 if self.small else 1.0
        cyan = (p[..., 0] > 235) & (p[..., 1] > 235) & (p[..., 2] < 40)
        amount, found = cyan.sum(1), []
        rows = np.nonzero(amount > 40 * size)[0]
        for part in np.split(rows, np.nonzero(np.diff(rows) > 2)[0] + 1) if len(rows) else []:
            if 5 * size <= len(part) <= 18 * size and amount[part].mean() < 84 * size:
                middle = (part[0] + part[-1]) / 2
                found.append((amount[part].sum(), middle + (4.7 if self.flip else -4.7) * size, self.small))
        return found

    def greens(self, f):
        """Everything that could be the player: how much green it has, its row, and if it looks like a small one."""
        found, p = [], f[:, 436:504].astype(np.int16)
        green = (p[..., 1] > 240) & (abs(p[..., 2] - 125) < 14) & (p[..., 0] < 25)
        amount = green.sum(1)       # the outline is enough; scenery can share the cyan middle
        for wide, least, low, high in ((5, 300, 0, 105), (3, 110, 25, 61)):     # the second is for a small one
            rows = np.nonzero(amount > wide)[0]
            if not len(rows):
                continue
            # the biggest unbroken group of rows is the player. In a ship that flies level there are 12
            # rows without green between the rider and the ship, and both together are the player.
            parts = np.split(rows, np.nonzero(np.diff(rows) > 18)[0] + 1)
            if wide == 3 and not self.small:    # the pieces after a crash are small too: be strict
                if found:
                    break
                parts = [max(parts, key=lambda r: amount[r].sum())]
            for part in parts:
                if amount[part].sum() >= least and low <= part[-1] - part[0] <= high:
                    found.append((amount[part].sum(), (part[0] + part[-1]) / 2, wide == 3))
        return found

    @staticmethod
    def spike(f):
        """Centre of the first white outline ahead, just above the floor."""
        row = f[496:498, 560:, :3].min(axis=2).max(axis=0)
        cols = np.nonzero(row > 200)[0]
        if not len(cols):
            return None
        cols = cols[cols < cols[0] + 60]
        return 560 + (cols[0] + cols[-1]) / 2


class Place(threading.Thread):
    """Keeps the position estimate honest by matching block edges on screen to the map."""

    LEFT, RIGHT, REACH = 560, 1100, 16   # columns used; largest correction in pixels

    def __init__(self, eyes, lv):
        super().__init__(daemon=True)
        self.eyes, self.on = eyes, True
        self.zero = None                 # time when the player was at x = 0; None = not playing
        self.log = []
        solid = lv.boxes[lv.boxes[:, 0] == SOLID]
        lefts = {(round(b[1]), round(b[2])) for b in solid}
        rights = {(round(b[3]), round(b[2])) for b in solid}
        sides = {}
        for x, _ in lefts ^ rights:      # sides shared by two blocks are not visible edges
            sides[x] = sides.get(x, 0) + 1
        self.sides = np.array(sorted(sides.items()), np.float64).reshape(-1, 2)

    def offset(self, frame, x):
        """How many units the real position is ahead of x, or None if unclear."""
        a, b = self.LEFT, self.RIGHT
        grey = cv2.cvtColor(np.ascontiguousarray(frame[40:510, a - 30:b + 30]), cv2.COLOR_BGRA2GRAY)
        edge = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), 400).sum(0)
        edge = edge - np.median(edge)
        cols = PLAYER + (self.sides[:, 0] - x) * PX - (a - 30)
        use = (cols > self.REACH + 2) & (cols < b - a + 60 - self.REACH - 2)
        if not use.any():
            return None
        cols, weight = cols[use], np.minimum(self.sides[use, 1], 4)
        tries = np.arange(-self.REACH, self.REACH + 1)
        score = np.array([(edge[np.round(cols - d).astype(int)] * weight).sum() for d in tries])
        top = int(score.argmax())
        rest = score[np.abs(tries - tries[top]) > 4]
        if score[top] < 2000 or score[top] < 1.35 * rest.max() or abs(tries[top]) > self.REACH - 2:
            return None
        return tries[top] / PX

    def run(self):
        recent = []
        while self.on:
            time.sleep(0.05)
            zero, frame, t = self.zero, self.eyes.frame, self.eyes.now[0]
            if zero is None:
                recent = []
            if zero is None or frame is None or self.eyes.turning or (t - zero) * SPEED < 700:
                continue
            x = (t - zero) * SPEED
            d = self.offset(frame, x)
            if d is None or self.zero != zero:
                continue
            # the drift is slow, so trust the middle of the last few readings
            recent = (recent + [x + d - (t - zero) * SPEED])[-7:]
            if len(recent) == 7:
                d = float(np.median(recent))
                if np.abs(np.array(recent) - d).mean() < 2.5:
                    move = max(min(0.3 * d, 1.0), -1.0)
                    self.zero = zero - move / SPEED
                    recent = [r - move for r in recent]
                    self.log.append((round(x), round(d, 1)))


class Recorder(threading.Thread):
    """Keeps half-size pictures of the run with the player's position, to teach the second AI."""

    def __init__(self, eyes, place, every=40):
        super().__init__(daemon=True)
        self.eyes, self.place, self.every, self.on = eyes, place, every, True
        self.pictures, self.notes = [], []

    def run(self):
        next_x, zero = 0, None
        while self.on:
            time.sleep(0.004)
            zero, now, frame = self.place.zero, self.eyes.now, self.eyes.frame
            if zero is None or frame is None or self.eyes.turning:
                next_x = 0
                continue
            x = (now[0] - zero) * SPEED
            if x >= next_x and now[1] is not None:
                self.pictures.append(cv2.resize(frame[..., :3], (W // 2, H // 2), interpolation=cv2.INTER_AREA))
                self.notes.append((x, now[1], time.perf_counter()))
                next_x = x + self.every


class Keys:
    def __init__(self):
        self.down = False

    def set(self, down):
        if down != self.down:
            u32.keybd_event(0x20, 0x39, 0 if down else 2, 0)
            self.down = down


def check():
    if u32.GetAsyncKeyState(VK_F8) & 0x8000:
        raise Stop("F8 pressed")
    if win32gui.GetWindowText(win32gui.GetForegroundWindow()) != TITLE:
        raise Stop("another window became active")


def sync(eyes, first, limit=6.0):
    """Waits for a fresh start and returns the time when the player was at x = 0."""
    begin = time.perf_counter()
    seen, last, row_ok = [], None, 0.0
    while time.perf_counter() - begin < limit:
        check()
        t, row, col = eyes.now
        if t == last:
            time.sleep(0.0005)
            continue
        last = t
        if row is not None and abs(row - 483) < 4:
            row_ok = t
        if col is None or t - row_ok > 0.15:     # the cube blinks right after a restart
            continue
        # every true reading of the first object gives the same start time; stray ones do not
        zero = t - (first - (col - PLAYER) / PX) / SPEED
        seen = [q for q in seen if t - q[0] < 0.6] + [(t, col, zero)]
        same = np.array([q for q in seen if abs(q[2] - zero) < 0.003])
        if len(same) >= 12 and same[0, 1] > 1050 and same[0, 1] - col > 40 and col < 1150:
            return float(np.median(same[:, 2])), float(same[:, 2].std())
    return None


def level_view(f):
    """True when the ship's floor and ceiling lines are at their resting places."""
    lines = f[:, 300:980:4, :3].min(axis=2) > 190
    return bool((lines[21:28].mean(1) > 0.3).any() and (lines[692:699].mean(1) > 0.3).any())


def attempt(eyes, place, keys, lv, presses, want, first, delay, shots=()):
    eyes.mirror = eyes.turning = False
    got = sync(eyes, first)
    if got is None:
        return None
    zero, spread = got
    place.zero, place.log = zero, []
    path, last, missing, gone, control = [], None, 0, 0, []
    shots = list(shots)
    frame_time = FRAME / HZ
    ship_since, height, speed, down = None, 0.0, 0.0, False
    while True:
        check()
        zero = place.zero
        now = time.perf_counter()
        i = int((now - zero + delay - SPREAD / HZ) / frame_time)
        t, row, _ = eyes.now
        here = (now - zero) * SPEED
        passed = [m for m in lv.mirrors if m[0] < here]
        eyes.mirror = bool(passed) and passed[-1][1]
        eyes.turning = bool(passed) and here - passed[-1][0] < TURN * SPEED
        if eyes.turning:
            row = None
        k = min(max(int((t - zero) * HZ), 0), len(want) - 1)
        if want[k, 4] == SHIP:
            if ship_since is None:
                settled = False
                ship_since, height, speed, before = t, want[k, 1], want[k, 3], t
            if t != last:
                dt = (t - before) * HZ
                before = t
                height += speed * 54 / HZ * dt
                up = -1 if want[k, 6] else 1
                speed += up * thrust(speed * up, keys.down) * dt
                speed = min(max(speed * up, -6.4), 8.0) * up
                # the camera needs a moment to settle after the portal
                settled = settled or t - ship_since > 1.5 or (t - ship_since > 0.3 and level_view(eyes.frame))
                if row is not None and settled:
                    seen = want[k, 5] + (697.5 - row) / PX
                    miss = seen - height
                    height += 0.5 * miss
                    speed += 0.12 * miss
                    down = bool(steer(height, speed, want[k, 1], want[k, 3], want[k, 6]))
                else:
                    height, speed = want[k, 1], want[k, 3]
                    down = bool(presses[min(max(i, 0), len(presses) - 1)])
            keys.set(down)
        else:
            ship_since = None
            keys.set(bool(presses[i]) if 0 <= i < len(presses) else False)
        if t != last:
            last = t
            path.append((round((t - zero) * SPEED, 1), row))
            if ship_since is not None:
                control.append((path[-1][0], row, round(height, 1), round(speed, 2), int(keys.down)))
            missing = missing + 1 if row is None and eyes.still > 0.2 else 0
            if shots and path[-1][0] >= shots[0]:
                PICTURES.append((path[-1][0], eyes.frame.copy()))
                shots.pop(0)
            gone = gone + 1 if row is None and not eyes.turning else 0
            if missing > 6 or eyes.still > 0.5 or gone > 70:
                break
        if now - zero > lv.end / SPEED + 1:
            break
        time.sleep(0.0005)
    keys.set(False)
    place.zero = None
    x = path[-missing - 1][0] if missing and len(path) > missing else path[-1][0]
    return {"x": x, "percent": round(100 * x / lv.end, 1), "spread_ms": round(spread * 1000, 2),
            "path": path, "place": place.log, "control": control}


def timing(path, want, block=500):
    """For each stretch of the level: how many ms the real cube runs ahead of the plan."""
    p = np.array([(x, np.nan if r is None else (FLOOR_ROW - r) / PX) for x, r in path])
    out = []
    for a in np.arange(0, p[-1, 0], block):
        q = p[(p[:, 0] >= a) & (p[:, 0] < a + block)]
        q = q[~np.isnan(q[:, 1])]
        if len(q) < 30:
            continue
        best = None
        for ms in range(-60, 61):
            w = np.interp(q[:, 0] + ms * SPEED / 1000, want[:, 0], want[:, 1])
            e = q[:, 1] - w
            err = float(np.abs(e - np.median(e)).mean())
            if best is None or err < best[0]:
                best = (err, ms)
        out.append(f"{a:.0f}:{best[1]:+d}ms/{best[0]:.1f}")
    return " ".join(out[-12:])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("level", type=int)
    a.add_argument("--attempts", type=int, default=3)
    a.add_argument("--seconds", type=float, default=45)
    a.add_argument("--delay", type=float, default=0, help="input plus screen delay in ms")
    a.add_argument("--shots", default="", help="save pictures from START:END:STEP into frames/")
    a.add_argument("--log", default="last_run.json")
    a.add_argument("--record", default="", help="save pictures of the run to this .npz file")
    a.add_argument("--every", type=float, default=40, help="units between recorded pictures")
    a = a.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    ctypes.windll.winmm.timeBeginPeriod(1)
    sys.setswitchinterval(0.0005)

    lv = Level(a.level)
    folder = Path(__file__).parent / "routes"
    saved = (folder if a.level < 100 else folder / "online") / f"{a.level}.json"
    if saved.exists():
        presses = np.array([int(c) for c in json.loads(saved.read_text())["presses"]], np.int8)
    else:
        presses, x, ok = plan(lv.boxes, lv.end)
        if not ok:
            sys.exit(f"no route: the planner is stuck at x={x:.0f}")
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"presses": "".join(map(str, presses))}))
    # the first thing the start detector will see: a spike's centre or a block's left side
    # (things nearer than 260 units go by before it is ready)
    low = lv.boxes[(lv.boxes[:, 0] <= HAZARD) & (lv.boxes[:, 2] < 10) & (lv.boxes[:, 4] > 8)]
    low = low[low[:, 1] > 260][0]
    first = float(low[1] if low[0] == SOLID else (low[1] + low[3]) / 2)

    win = win32gui.FindWindow(None, TITLE)
    left, top = win32gui.ClientToScreen(win, (0, 0))
    if win32gui.GetClientRect(win)[2:] != (W, H):
        sys.exit("the game must be in a 1280x720 window")
    want = trace(lv.boxes, lv.end, presses)
    eyes, keys, runs = Eyes(left, top), Keys(), []
    eyes.start()
    place = Place(eyes, lv)
    place.start()
    recorder = Recorder(eyes, place, a.every)
    if a.record:
        recorder.start()
    begin = time.perf_counter()
    try:
        while len(runs) < a.attempts and time.perf_counter() - begin < a.seconds:
            r = attempt(eyes, place, keys, lv, presses, want, first, a.delay / 1000,
                        range(*map(int, a.shots.split(":"))) if a.shots else ())
            if r is None:
                print("could not see the start of an attempt")
                break
            runs.append(r)
            done = r["x"] > lv.end - 450
            print(f"attempt {len(runs)}: {'FINISHED, ' if done else ''}reached {r['percent']}% (x={r['x']:.0f}), "
                  f"start timing spread {r['spread_ms']} ms", flush=True)
            seen = np.array(r["place"]).reshape(-1, 2)
            print(f"   {len(seen)} position checks, last corrections (units):", seen[-10:, 1].tolist())
            print("   ahead of plan / mismatch:", timing(r["path"], want), flush=True)
            if done:
                break
    except Stop as e:
        print("stopped:", e)
    finally:
        keys.set(False)
        eyes.on = place.on = recorder.on = False
    if recorder.pictures:
        Path(a.record).parent.mkdir(exist_ok=True)
        np.savez(a.record, pictures=np.array(recorder.pictures), notes=np.array(recorder.notes), want=want)
    if PICTURES:
        out = Path(__file__).parent / "frames"
        out.mkdir(exist_ok=True)
        for x, f in PICTURES:
            cv2.imwrite(str(out / f"{a.level}_{x:.0f}.png"), f[..., :3])
    print(f"screen readings per second: {eyes.count / (time.perf_counter() - begin):.0f}")
    Path(a.log).write_text(json.dumps({"runs": runs, "want": np.round(want[::2], 2).tolist()}))


if __name__ == "__main__":
    main()
