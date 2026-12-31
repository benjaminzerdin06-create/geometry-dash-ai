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

from sim import FLOOR, HZ, MODE, SHIP, SPEED, Y, index, start_state, step

REST = 514.7                    # the floor's row when the camera is down
TOP, BOTTOM = 200, 480          # rows between which the camera keeps a cube (measured in recordings)
KEY = 3                         # steps before the game reacts to a key (LAG in live.py)
WAIT = 1.0                      # seconds between a crash and the next attempt
EVENTS = 512
COUNT, T, ROW, STOP, READY, KEYS, TRUE_X, DEATHS, BEST, WON = range(10)


class Camera:
    """Where the floor is on the screen, 60 times a second."""

    def __init__(self):
        self.floor = REST

    def move(self, s):
        if s[MODE] == 0:
            row = self.floor - s[Y] * 2.25
            want = max(self.floor + max(TOP - row, 0) - max(row - BOTTOM, 0), REST)
            self.floor += (want - self.floor) / (10 if want > self.floor else 6)
        else:
            want = (697.5 if s[MODE] == SHIP else 628) + s[FLOOR] * 2.25
            self.floor += (want - self.floor) / 10


class Board:
    """Memory shared by the pretend game and the player."""

    def __init__(self, name=None):
        size = 8 * (10 + 2 * EVENTS) + 2 * 640 * 360 * 3
        self.mem = shared_memory.SharedMemory(name, create=name is None, size=size)
        self.n = np.ndarray(10, np.float64, self.mem.buf)
        self.keys = np.ndarray((EVENTS, 2), np.float64, self.mem.buf, 80)
        self.pic = np.ndarray((2, 360, 640, 3), np.uint8, self.mem.buf, 80 + 16 * EVENTS)
        if name is None:
            self.n[:] = 0


def game(name, number, seed, log):
    """Runs attempt after attempt until told to stop. log = file for what was really going on."""
    from draw import Scene
    cv2.setNumThreads(1)
    board, scene = Board(name), Scene(number)
    n, boxes, end = board.n, scene.level.boxes, scene.level.end - 340
    lo, hi = index(boxes, end + 400)
    rng = np.random.default_rng(seed)
    step(start_state(), 0.0, 0, boxes, lo, hi)
    scene.picture(500, REST, np.random.default_rng(0), row=400)
    n[READY], truth = 1, []

    def show(x, camera, s, t, colours, alive=True):
        k = (int(n[COUNT]) + 1) % 2
        row = camera.floor - s[Y] * 2.25
        # a crashed player is gone: draw it off the screen
        board.pic[k] = scene.picture(x, camera.floor, np.random.default_rng(colours), row=row if alive else -400)
        n[T], n[ROW], n[TRUE_X] = t, row + rng.normal(0, 1.0) if alive and 20 < row < 700 else np.nan, x
        n[COUNT] += 1

    while not n[STOP]:
        s, camera, colours, begin = start_state(), Camera(), int(rng.integers(1 << 30)), time.perf_counter()
        k, used, down, alive = 0, int(n[KEYS]), 0, True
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
            show(k * SPEED / HZ, camera, s, t, colours)
            truth.append((n[DEATHS], t, k * SPEED / HZ, camera.floor, s[Y], s[MODE]))
        x = k * SPEED / HZ
        n[BEST] = max(n[BEST], x)
        if alive:
            n[WON] = 1
        else:
            n[DEATHS] += 1
        until = time.perf_counter() + (WAIT if not alive else 1e9)
        show(x, camera, s, time.perf_counter(), colours, False)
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

    def run(self):
        n, last = self.board.n, 0
        while self.on:
            c = int(n[COUNT])
            if c == last:
                time.sleep(0.0005)
                continue
            t, row = n[T], n[ROW]
            half = self.board.pic[c % 2].copy()
            if n[COUNT] > c + 1:
                continue
            last = c
            self.frame = cv2.resize(half, (1280, 720), interpolation=cv2.INTER_NEAREST)
            self.now = (t, None if np.isnan(row) else float(row), None)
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
