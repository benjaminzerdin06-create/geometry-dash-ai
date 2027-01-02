"""A pretend Geometry Dash, for finding the second AI's mistakes without the real game.

    python live.py --pretend 490078 --seconds 300

It plays a level file with the physics in sim.py, moves the camera the way the game does, and
draws what would be on the screen (draw.py). The player in live.py runs on it unchanged: it gets
pictures and gives key presses, in real time, and knows nothing else about the level. It needs no
window, so several can run at once while the PC is used for something else.
"""
import multiprocessing as mp
import threading
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

from speed import Clock

from camera import FIRST
from turn import ME
from sim import CUBE, BALL, FLIP, FLOOR, HZ, MODE, SMALL, SPEED, Y, index, start_state, step

REST = 514.7                    # the floor's row when the camera is down
TOP, BOTTOM = 200, 450          # rows between which the camera keeps a cube (measured in recordings)
KEY = 3                         # steps before the game reacts to a key (LAG in live.py)
WAIT = 1.0                      # seconds between a crash and the next attempt
EVENTS = 512
TURN = 0.5                      # seconds that a mirror portal takes to turn the picture over
COUNT, T, ROW, STOP, READY, KEYS, TRUE_X, DEATHS, BEST, WON, COL = range(11)


class Camera:
    """Where the floor is on the screen, 60 times a second."""

    def __init__(self):
        self.floor = FIRST

    def move(self, s):
        if s[MODE] == CUBE:
            row = self.floor - s[Y] * 2.25
            top, bottom = (720 - BOTTOM, 720 - TOP) if s[FLIP] else (TOP, BOTTOM)       # turned over when it falls up
            want = max(self.floor + max(top - row, 0) - max(row - bottom, 0), REST)
            self.floor += (want - self.floor) / 10
        else:
            want = (628 if s[MODE] == BALL else 697.5) + s[FLOOR] * 2.25
            self.floor += (want - self.floor) / 10


class Board:
    """Memory shared by the pretend game and the player."""

    def __init__(self, name=None):
        size = 8 * (12 + 2 * EVENTS) + 2 * 640 * 360 * 3
        self.mem = shared_memory.SharedMemory(name, create=name is None, size=size)
        self.n = np.ndarray(12, np.float64, self.mem.buf)
        self.keys = np.ndarray((EVENTS, 2), np.float64, self.mem.buf, 96)
        self.pic = np.ndarray((2, 360, 640, 3), np.uint8, self.mem.buf, 96 + 16 * EVENTS)
        if name is None:
            self.n[:] = 0


def turned(pic, side, row):
    """The picture on its way to its mirror image. side = 1 normal, -1 mirrored. Returns it and the player's column."""
    col = 640 + (ME - 640) * side
    if side == 1:
        return pic, col
    if side == -1:
        return cv2.flip(pic, 1), col
    wide = max(int(320 * abs(side)), 1)                 # everything slides through the middle
    small = cv2.resize(pic if side > 0 else cv2.flip(pic, 1), (2 * wide, 360))
    out = cv2.copyMakeBorder(small, 0, 0, 320 - wide, 320 - wide, cv2.BORDER_REPLICATE)
    if row > 0:                                         # the player itself keeps its shape
        r, c = min(max(int(row / 2), 24), 335), int(col / 2)
        out[r - 24:r + 24, c - 24:c + 24] = pic[r - 24:r + 24, 235 - 24:235 + 24]
    return out, col


def game(name, number, seed, log):
    """Runs attempt after attempt until told to stop. log = file for what was really going on."""
    from draw import Scene
    cv2.setNumThreads(1)
    board, scene = Board(name), Scene(number)
    clock = Clock(scene.level.boxes)
    n, boxes, end = board.n, clock.boxes(scene.level.boxes), float(clock.to_u(scene.level.end - 340))
    lo, hi = index(boxes, end + 400)
    rng = np.random.default_rng(seed)
    step(start_state(), 0.0, 0, boxes, lo, hi)
    scene.picture(500, REST, np.random.default_rng(0), row=400)
    n[READY], truth = 1, []

    def show(x, camera, s, t, colours, side=1, alive=True):
        k = (int(n[COUNT]) + 1) % 2
        row = camera.floor - s[Y] * 2.25
        # a crashed player is gone: draw it off the screen
        x = float(clock.to_x(x))
        pic = scene.picture(x, camera.floor, np.random.default_rng(colours), row=row if alive else -400, small=s[SMALL] > 0)
        board.pic[k], n[COL] = turned(pic, side, row if alive else -400)
        n[T], n[ROW], n[TRUE_X] = t, row + rng.normal(0, 1.0) if alive and 20 < row < 700 else np.nan, x
        n[COUNT] += 1

    while not n[STOP]:
        s, camera, colours, begin = start_state(), Camera(), int(rng.integers(1 << 30)), time.perf_counter()
        k, used, down, alive = 0, int(n[KEYS]), 0, True
        side, goal, turn, was = 1, 1, 0.0, 1    # which way round the picture is, since when it turns and from where
        down = int(board.keys[(used - 1) % EVENTS, 1]) if used else 0
        while alive and k * SPEED / HZ < end and not n[STOP]:
            t = time.perf_counter()
            while k < (t - begin) * HZ and alive:           # every step up to now, with the keys as they were
                while used < n[KEYS] and board.keys[used % EVENTS, 0] <= begin + (k - KEY) / HZ:
                    down = int(board.keys[used % EVENTS, 1])
                    used += 1
                k += 1
                alive = step(s, k * SPEED / HZ, down, boxes, lo, hi) > 0
                if k % 4 == 0:
                    camera.move(s)
            passed = [-1 if m[1] else 1 for m in scene.level.mirrors if m[0] < float(clock.to_x(k * SPEED / HZ)) + 20]
            if passed and passed[-1] != goal:
                goal, turn, was = passed[-1], t, side
            part = min((t - turn) / TURN, 1.0)
            side = was + (goal - was) * (2 * part ** 2 if part < 0.5 else 1 - 2 * (1 - part) ** 2)
            show(k * SPEED / HZ, camera, s, t, colours, side)
            truth.append((n[DEATHS], t, float(clock.to_x(k * SPEED / HZ)), camera.floor, s[Y], s[MODE], side, s[SMALL]))
        x = k * SPEED / HZ
        n[BEST] = max(n[BEST], x)
        if alive:
            n[WON] = 1
        else:
            n[DEATHS] += 1
        until = time.perf_counter() + (WAIT if not alive else 1e9)
        show(x, camera, s, time.perf_counter(), colours, side, False)
        while time.perf_counter() < until and not n[STOP]:  # the picture stands still
            n[T], n[ROW] = time.perf_counter(), np.nan
            n[COUNT] += 2
            time.sleep(0.01)
    if log:
        np.save(log, np.array(truth))


class Eyes(threading.Thread):
    """Stands in for the screen: same fields as play.Eyes."""

    def __init__(self, number, seed=0, log=""):
        super().__init__(daemon=True)
        self.board = Board()
        self.process = mp.Process(target=game, args=(self.board.mem.name, number, seed, log), daemon=True)
        self.process.start()
        self.on, self.now, self.frame, self.count = True, (0.0, None, None), None, 0
        self.mirror, self.rng = False, np.random.default_rng(seed)

    def run(self):
        n, last = self.board.n, 0
        while self.on:
            c = int(n[COUNT])
            if c == last:
                time.sleep(0.0005)
                continue
            t, row, col = n[T], n[ROW], n[COL]
            half = self.board.pic[c % 2].copy()
            if n[COUNT] > c + 1:
                continue
            last = c
            frame = cv2.resize(half, (1280, 720), interpolation=cv2.INTER_NEAREST)
            if self.mirror:
                frame, col = cv2.flip(frame, 1), 1279 - col
            self.frame = frame
            spot = None if np.isnan(row) else (float(col + self.rng.normal(0, 1.0)), float(row))
            self.now = (t, spot[1] if spot and abs(col - ME) < 35 else None, spot)
            self.count += 1
        n[STOP] = 1
        self.process.join(10)


class Keys:
    """Stands in for the keyboard: every change is noted with its time."""

    def __init__(self, eyes):
        self.board, self.down = eyes.board, False

    def set(self, down):
        if down != self.down:
            b = self.board
            b.keys[int(b.n[KEYS]) % EVENTS] = time.perf_counter(), down
            b.n[KEYS] += 1
            self.down = down
