"""The second AI's eyes: a small network that labels what is in a picture of the game.

Every 5 x 5 unit spot of the screen gets one label: empty, solid, hazard, or one of the
kinds of portals, pads and orbs.
It runs on the processor only and needs nothing but numpy and OpenCV.
"""
import cv2
import numpy as np

NAMES = ["empty", "solid", "hazard", "cube portal", "ship portal", "ball portal", "normal gravity",
         "flipped gravity", "yellow pad", "pink pad", "blue pad", "yellow orb", "pink orb", "blue orb",
         "UFO portal", "normal size", "small size", "wave portal", "brick", "half speed", "normal speed", "double speed", "triple speed", "fourfold speed", "coin"]
# label -> (what it is for the planner, its action)
KINDS = {1: (0, 0), 2: (1, 0), 3: (2, 0), 4: (2, 1), 5: (2, 2), 6: (2, 10), 7: (2, 11),
         8: (3, 0), 9: (3, 1), 10: (3, 2), 11: (4, 0), 12: (4, 1), 13: (4, 2),
         14: (2, 3), 15: (2, 20), 16: (2, 21), 17: (2, 4), 18: (0, 1), 19: (2, 30), 20: (2, 31), 21: (2, 32), 22: (2, 33), 23: (2, 34), 24: (5, 0)}
LABEL = {v: k for k, v in KINDS.items()}
W, H = 228, 128                 # size the picture is shrunk to: one pixel is 2.5 units
UNIT = W * 2.25 / 1280          # pixels per game unit in the small picture
PLAYER = 469.5 * W / 1280       # the player's column
R = 8                           # a spot is judged from the 17 x 17 pixels around it,
                                # and from 11 x 11 pixels of a picture three times smaller
COLS = np.arange(int(PLAYER) - 40, W - 14, 2)
ROWS = np.arange(2, H - 1, 2)


def shrink(picture):
    return cv2.resize(picture[..., :3], (W, H), interpolation=cv2.INTER_AREA)


def ready(picture):
    """The part of a picture that the big network looks at: a pixel is 1.25 units, a spot 4 x 4 pixels."""
    return cv2.resize(picture[..., :3], (2 * W, 2 * H), interpolation=cv2.INTER_AREA)[2 * ROWS[0]:, 2 * COLS[0]:]


def truth(boxes, x, floor):
    """The right labels for a picture, from the level map. floor is the floor's row in 720p."""
    out = np.zeros((len(ROWS), len(COLS)), np.uint8)
    ux = x + (COLS + 0.5 - PLAYER) / UNIT
    uy = (floor * H / 720 - ROWS - 0.5) / UNIT
    near = boxes[(boxes[:, 3] > ux[0] - 20) & (boxes[:, 1] < ux[-1] + 20)]
    for kind in (5, 3, 4, 2, 0, 1):                    # dangerous things are drawn last
        for b in near[(near[:, 0] == kind) & (near[:, 5] < 50)]:        # from 50 on: portals for a second player, they have no label yet
            l, d, r, u = b[1:5]
            if kind == 1 and b[5] == 1:             # a round one
                away = ((uy[:, None] - (d + u) / 2) / (u - d)) ** 2 + ((ux - (l + r) / 2) / (r - l)) ** 2
                out[away < 0.25] = LABEL[1, 0]
                continue
            if kind == 1:                           # tiny hitboxes: mark a little more
                l, r, d, u = l - 3, r + 3, d - 2, u + 2
            elif kind == 3:
                l, r, d, u = l - 2, r + 2, d - 4, u + 4
            elif kind == 2:                         # several portals in one place: mark a part of it for each
                here = near[(near[:, 0] == 2) & (abs(near[:, 1] - l) < 20) & (abs(near[:, 2] - d) < 25), 5] // 10
                order = [g for g in (0, 2, 1, 3) if g in here]  # from the top: way of moving, size, gravity, speed
                i, tall = order.index(b[5] // 10), (u - d) / len(order)
                d, u = u - (i + 1) * tall, u - i * tall
            out[np.ix_((uy > d) & (uy < u), (ux > l) & (ux < r))] = LABEL[kind, int(b[5])]
    out[uy < 0] = 1                                 # below the floor
    return out


def pieces(small, rows, cols):
    """The colours around each spot, close by and further away: (spots, 3 colours, pixels)."""
    far = cv2.resize(small, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
    out = []
    for p, r, a, b in ((small, R, rows, cols), (far, 5, np.minimum(rows // 3, H // 3 - 1), np.minimum(cols // 3, W // 3 - 1))):
        p = cv2.copyMakeBorder(p, r, r, r, r, cv2.BORDER_REPLICATE)
        v = np.lib.stride_tricks.sliding_window_view(p, (2 * r + 1, 2 * r + 1), axis=(0, 1))[a, b]
        out.append(v.reshape(len(rows), 3, -1))
    return np.concatenate(out, 2)


def even(v):
    """Makes the colours independent of the level's brightness."""
    v = v.astype(np.float32) / 255
    v -= v.mean((1, 2), keepdims=True)
    return v / (v.std((1, 2), keepdims=True) + 0.05)


def patches(small, rows, cols):
    return even(pieces(small, rows, cols)).reshape(len(rows), -1)


class Net:
    """Two hidden layers, trained with Adam."""

    def __init__(self, sizes=(1230, 96, 48, len(NAMES)), seed=0):
        rng = np.random.default_rng(seed)
        self.w = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.m = [[np.zeros_like(p), np.zeros_like(p)] for p in self.w + self.b]
        self.t = 0

    def run(self, x):
        keep = [x]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
            keep.append(x)
        return keep

    def learn(self, x, y, weight, rate=1e-3, decay=1e-4):
        keep = self.run(x)
        z = keep[-1] - keep[-1].max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y] + 1e-9).mean()
        g = p
        g[np.arange(len(y)), y] -= 1
        g *= (weight[y] / len(y))[:, None]
        gw, gb = [], []
        for i in reversed(range(len(self.w))):
            gw.insert(0, keep[i].T @ g + decay * self.w[i])
            gb.insert(0, g.sum(0))
            if i:
                g = (g @ self.w[i].T) * (keep[i] > 0)
        self.t += 1
        for p, d, m in zip(self.w + self.b, gw + gb, self.m):
            m[0] += 0.1 * (d - m[0])
            m[1] += 0.001 * (d * d - m[1])
            p -= rate * (m[0] / (1 - 0.9 ** self.t)) / (np.sqrt(m[1] / (1 - 0.999 ** self.t)) + 1e-8)
        return loss

    def save(self, path):
        np.savez_compressed(path, **{f"w{i}": w.astype(np.float16) for i, w in enumerate(self.w)},
                            **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls((1, 1))
        n = len(d.files) // 2
        net.w = [d[f"w{i}"].astype(np.float32) for i in range(n)]
        net.b = [d[f"b{i}"] for i in range(n)]
        return net


def load(path):
    """Opens trained eyes: .pt files are the big network, which runs on the graphics card."""
    if str(path).endswith(".pt"):
        from teach_gpu import Seer
        return Seer(path)
    net = Net.load(path)
    net.run(np.zeros((9, len(net.w[0])), np.float32))
    return net


def look(net, picture):
    """Labels for every spot of a picture, as a small map."""
    r, c = np.meshgrid(ROWS, COLS, indexing="ij")
    return net.run(patches(shrink(picture), r.ravel(), c.ravel()))[-1].argmax(1).reshape(r.shape)
