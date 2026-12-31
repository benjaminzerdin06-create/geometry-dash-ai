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

import mss
import numpy as np
import win32gui

from levels import HAZARD, Level
from sim import FRAME, HZ, SHIP, SPEED, plan, steer, trace

u32 = ctypes.windll.user32
TITLE = "Geometry Dash"
W, H = 1280, 720
PX = H / 320                    # pixels per unit
PLAYER = 469.5                  # the player's screen x
FLOOR_ROW = 514.7               # the floor's screen row while the camera is low
VK_F8 = 0x77


PICTURES = []


class Stop(Exception):
    pass


class Eyes(threading.Thread):
    """Grabs a strip of the window over and over and keeps the newest reading."""

    def __init__(self, left, top):
        super().__init__(daemon=True)
        self.area = {"left": left, "top": top, "width": W, "height": H}
        self.on = True
        self.now = (0.0, None, None)     # time, player row, spike centre column
        self.count = 0
        self.frame = None

    def run(self):
        with mss.MSS() as m:
            while self.on:
                t = time.perf_counter()
                f = np.frombuffer(m.grab(self.area).bgra, np.uint8).reshape(H, W, 4)
                self.now = (t, self.player(f), self.spike(f))
                self.frame = f
                self.count += 1

    @staticmethod
    def player(f):
        p = f[:, 436:504].astype(np.int16)
        green = (p[..., 1] > 200) & (p[..., 2] < 200) & (p[..., 2] > 80) & (p[..., 0] < 80)
        cyan = (p[..., 1] > 200) & (p[..., 2] < 80) & (p[..., 0] > 200)
        amount = (green | cyan).sum(1)
        rows = np.nonzero(amount > 5)[0]
        if not len(rows):
            return None
        # the biggest unbroken group of rows is the player
        parts = np.split(rows, np.nonzero(np.diff(rows) > 12)[0] + 1)
        part = max(parts, key=lambda r: amount[r].sum())
        if amount[part].sum() < 450 or part[-1] - part[0] > 105:
            return None
        return (part[0] + part[-1]) / 2

    @staticmethod
    def spike(f):
        """Centre of the first white outline ahead, just above the floor."""
        row = f[496:498, 560:, :3].min(axis=2).max(axis=0)
        cols = np.nonzero(row > 200)[0]
        if not len(cols):
            return None
        cols = cols[cols < cols[0] + 60]
        return 560 + (cols[0] + cols[-1]) / 2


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
    seen, last = [], None
    while time.perf_counter() - begin < limit:
        check()
        t, row, col = eyes.now
        if t == last:
            time.sleep(0.0005)
            continue
        last = t
        if row is None or abs(row - 483) > 4 or col is None:
            seen = []
            continue
        if seen and not (-40 < col - seen[-1][1] < 1):
            seen = []
        if not seen and col < 1050:      # must watch it come in from the right
            continue
        seen.append((t, col))
        if len(seen) >= 12 and col < 1150:
            a = np.array(seen)
            x = first - (a[:, 1] - PLAYER) / PX
            zero = a[:, 0] - x / SPEED
            return float(np.median(zero)), float(zero.std())
    return None


def attempt(eyes, keys, lv, presses, want, first, delay, shots=()):
    got = sync(eyes, first)
    if got is None:
        return None
    zero, spread = got
    path, last, missing = [], None, 0
    shots = list(shots)
    frame_time = FRAME / HZ
    ship_since, height, speed, down = None, 0.0, 0.0, False
    while True:
        check()
        now = time.perf_counter()
        i = int((now - zero + delay) / frame_time)
        t, row, _ = eyes.now
        k = min(max(int((t - zero) * HZ), 0), len(want) - 1)
        if want[k, 4] == SHIP:
            if ship_since is None:
                ship_since, height, speed, before = t, want[k, 1], want[k, 3], t
            if t != last:
                dt = (t - before) * HZ
                before = t
                height += speed * 54 / HZ * dt
                speed += (want[k, 3] - speed) * 0.02
                # the camera needs a moment to settle after the portal
                if row is not None and t - ship_since > 0.6:
                    seen = want[k, 5] + (697.5 - row) / PX
                    miss = seen - height
                    height += 0.5 * miss
                    speed += 0.12 * miss
                    down = bool(steer(height, speed, want[k, 1], want[k, 3]))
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
            missing = missing + 1 if row is None else 0
            if shots and path[-1][0] >= shots[0]:
                PICTURES.append((path[-1][0], eyes.frame.copy()))
                shots.pop(0)
            if missing > (12 if not shots else 400):
                break
        if now - zero > lv.end / SPEED + 1:
            break
        time.sleep(0.0005)
    keys.set(False)
    x = path[-missing - 1][0] if missing and len(path) > missing else path[-1][0]
    return {"x": x, "percent": round(100 * x / lv.end, 1), "spread_ms": round(spread * 1000, 2),
            "path": path}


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
    a = a.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    ctypes.windll.winmm.timeBeginPeriod(1)
    sys.setswitchinterval(0.0005)

    lv = Level(a.level)
    saved = Path(__file__).parent / "routes" / f"{a.level}.json"
    if saved.exists():
        presses = np.array([int(c) for c in json.loads(saved.read_text())["presses"]], np.int8)
    else:
        presses, x, ok = plan(lv.boxes, lv.end)
        if not ok:
            sys.exit(f"no route: the planner is stuck at x={x:.0f}")
        saved.parent.mkdir(exist_ok=True)
        saved.write_text(json.dumps({"presses": "".join(map(str, presses))}))
    hz = lv.boxes[lv.boxes[:, 0] == HAZARD]
    first = float((hz[0, 1] + hz[0, 3]) / 2)

    win = win32gui.FindWindow(None, TITLE)
    left, top = win32gui.ClientToScreen(win, (0, 0))
    if win32gui.GetClientRect(win)[2:] != (W, H):
        sys.exit("the game must be in a 1280x720 window")
    want = trace(lv.boxes, lv.end, presses)
    eyes, keys, runs = Eyes(left, top), Keys(), []
    eyes.start()
    begin = time.perf_counter()
    try:
        while len(runs) < a.attempts and time.perf_counter() - begin < a.seconds:
            r = attempt(eyes, keys, lv, presses, want, first, a.delay / 1000,
                        range(*map(int, a.shots.split(":"))) if a.shots else ())
            if r is None:
                print("could not see the start of an attempt")
                break
            runs.append(r)
            print(f"attempt {len(runs)}: reached {r['percent']}% (x={r['x']:.0f}), "
                  f"start timing spread {r['spread_ms']} ms", flush=True)
            print("   ahead of plan / mismatch:", timing(r["path"], want), flush=True)
    except Stop as e:
        print("stopped:", e)
    finally:
        keys.set(False)
        eyes.on = False
    if PICTURES:
        import cv2
        out = Path(__file__).parent / "frames"
        out.mkdir(exist_ok=True)
        for x, f in PICTURES:
            cv2.imwrite(str(out / f"{a.level}_{x:.0f}.png"), f[..., :3])
    print(f"screen readings per second: {eyes.count / (time.perf_counter() - begin):.0f}")
    Path(a.log).write_text(json.dumps({"runs": runs, "want": np.round(want[::2], 2).tolist()}))


if __name__ == "__main__":
    main()
