"""Plays a level in the real game with what drill.py learned about it, deciding anew 60 times a second.

    python real.py LEVEL [--attempts N] [--seconds S] [--log FILE.npz]

Learn the level first (drill.py LEVEL --save), and open it in the game, in a 1280x720 window. F8 stops it, and so does
switching to another window. It only looks at the screen and presses Space.
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import win32gui

from drill import AIM, BASE, SKILLS, Skill, load
from levels import Level
from pilot import Pilot, one
from spot import Finder
from live import ROW1, START, Cut
from play import H, TITLE, TURN, W, Eyes, Keys, Stop, check
from sim import FLIP, FRAME, HZ, MODE, SMALL, SPEED, UFO

CLOCK = 2.5                     # steps that the start is off, typically
DELAY, UNSURE = -2.0, 1.5        # steps from a key to the first picture of it, before it has measured that


def restart(eyes, limit=12):
    """Waits until the picture jumps back to the start, and returns when the player was at x = 0. None = nothing happened."""
    begin, cut, before, last = time.perf_counter(), Cut(), [], None
    start, froze, there, met = None, None, 0.0, 0
    while time.perf_counter() - begin < limit:
        check()
        t, row, _ = eyes.now
        if t == last or eyes.frame is None:
            time.sleep(0.0003)
            continue
        last, frame = t, eyes.frame
        small = frame[::12, ::12, :3].astype(np.int16)
        before = [v for v in before if t - v[0] < 0.2] + [(t, small)]
        than = [v[1] for v in before if t - v[0] >= 0.03]
        moved = (abs(small - than[-1]).max(2) > 8).mean() if than else 1.0
        if row is not None and not froze:
            met += 1                                    # it was in the middle of a try: that has to end first
        if cut.see(frame[::4, ::4, :3].copy()) and t - there > 0.15 and met > 20:
            start = t
        if moved < 0.02:
            froze = froze or t
        else:
            if froze and t - froze > 0.25 and met > 20:
                start = t
            froze = None
        if start and t - start > 0.3:
            start = None
        if start and row is not None and abs(row - ROW1) < 5:
            return start - START / SPEED
        there = t if row is not None else there
    return None


def attempt(eyes, keys, skill, mirrors, delay, seed, film=None):
    """One try. Returns how far it got (time units), how late it thinks keys are, and notes about every picture and key."""
    eyes.mirror = eyes.turning = eyes.small = eyes.ufo = eyes.flip = False
    zero = restart(eyes)
    if zero is None:
        return None
    pilot = Pilot(skill, delay=delay, unsure=UNSURE, jitter=1.0, clock=CLOCK, seed=seed)
    two = bool((skill.boxes[:, 5] == 50).any())         # otherwise a second player can only be a mistake
    last, far, unseen, lost = None, 0.0, 0, False
    i = max(int((time.perf_counter() - zero) * HZ) // FRAME + 1, 1)
    pictures, pressed = [], []
    while True:
        late = float(pilot.D @ pilot.W) if pilot.W.sum() > 0 else delay
        send = zero + (FRAME * i + BASE + AIM + 0.5 - late) / HZ
        while True:
            check()
            now = time.perf_counter()
            if now >= send - 0.002:
                break
            t, row, row2 = eyes.both
            if t == last:
                time.sleep(0.0003)
                continue
            last = t
            u = (t - zero) * SPEED
            passed = [m for m in mirrors if m[0] < u]
            eyes.mirror = bool(passed) and bool(passed[-1][1])
            eyes.turning = bool(passed) and u - passed[-1][0] < TURN * SPEED
            row, row2 = (None, None) if eyes.turning else (row, row2 if two else None)
            lost = not pilot.see(int((t - zero) * HZ), row, row2)
            if not lost:                                # a small player is harder to find, so its eyes have to know
                best = pilot.S[int(pilot.W.argmax())]
                eyes.small, eyes.ufo, eyes.flip = bool(best[SMALL]), best[MODE] == UFO, bool(best[FLIP])
            unseen = 0 if row is not None or eyes.turning else unseen + 1
            far = u if row is not None and not lost and pilot.off < 6 else far      # not the pieces after a crash
            if film is not None and unseen > 2 and unseen % 8 == 3 and len(film) < 80 and eyes.frame is not None:
                film.append((u, eyes.frame[:, 200:840, :3].copy()))
            pictures.append((t - zero, np.nan if row is None else row, pilot.off, late, float(pilot.T @ pilot.W),
                             np.nan if row2 is None else row2))
            # some levels never look still after a crash, but then nobody is where a player could be any more
            if eyes.still > 0.3 or lost or unseen > 120:
                keys.set(False)
                return far, late, pictures, pressed
        if u_end(now, zero) > skill.reached + SPEED:
            keys.set(False)
            return skill.reached, late, pictures, pressed
        if not lost and i + 2 < skill.frames and pilot.choose(i)[0]:
            while time.perf_counter() < send:
                pass
            keys.set(not pilot.down)
            at = time.perf_counter() - zero
            pilot.pressed(at * HZ, 1 - pilot.down)
            pressed.append((at, pilot.down))
        # the next frame that there is still time for
        i = max(i + 1, int(((time.perf_counter() - zero) * HZ + late - BASE - AIM) // FRAME) + 1)


def u_end(now, zero):
    return (now - zero) * SPEED


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("level", type=int)
    a.add_argument("--attempts", type=int, default=5)
    a.add_argument("--seconds", type=float, default=300)
    a.add_argument("--log", default="")
    a.add_argument("--film", default="", help="a folder for pictures in which it did not find the player")
    a = a.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    ctypes.windll.winmm.timeBeginPeriod(1)
    sys.setswitchinterval(0.0005)
    skill, (_, end, clock) = Skill.load(SKILLS / str(a.level)), load(a.level)
    lv = Level(a.level)
    one(skill, 0)                                       # so that everything is compiled before it counts
    mirrors = [(float(clock.to_u(m[0])), m[1]) for m in lv.mirrors]
    win = win32gui.FindWindow(None, TITLE)
    if not win or win32gui.GetClientRect(win)[2:] != (W, H):
        sys.exit("the game must be open in a 1280x720 window")
    eyes, keys = Eyes(*win32gui.ClientToScreen(win, (0, 0)), Finder()), Keys()
    eyes.start()
    film = [] if a.film else None
    begin, delay, log = time.perf_counter(), DELAY, {}
    try:
        for n in range(1, a.attempts + 1):
            if time.perf_counter() - begin > a.seconds:
                break
            got = attempt(eyes, keys, skill, mirrors, delay, n, film)
            if got is None:
                print("could not see the start of an attempt", flush=True)
                break
            far, delay, pictures, pressed = got
            log[f"pictures{n}"], log[f"keys{n}"] = np.array(pictures), np.array(pressed)
            done = far >= skill.reached
            print(f"attempt {n}: {'came to the end' if done else 'reached'} {100 * far / end:.0f}% (x={float(clock.to_x(far)):.0f}), "
                  f"{len(pictures) / max(pictures[-1][0] - pictures[0][0], 1):.0f} pictures a second, keys {delay:.1f} steps late", flush=True)
            if done:
                break
    except Stop as e:
        print("stopped:", e, flush=True)
    finally:
        keys.set(False)
        eyes.on = False
    for k, (u, f) in enumerate(film or []):
        Path(a.film).mkdir(exist_ok=True)
        cv2.imwrite(str(Path(a.film) / f"{k:03}_{float(clock.to_x(u)):.0f}.png"), f)
    if a.log:
        np.savez(a.log, **log)


if __name__ == "__main__":
    main()
