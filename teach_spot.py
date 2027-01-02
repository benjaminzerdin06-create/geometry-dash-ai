"""Trains the small network that finds the player's height in the picture (spot.pt), on the graphics card.

Its practice pictures: strips of recordings of the real game, away from the player, with the player
drawn into them (spot_art.py) at a place that is known exactly.
    python teach_spot.py OUT.pt FOLDER... [--minutes 4] [--look FILE.png]
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spot_art import CYAN, GREEN, SIZE, whole

HIGH, WIDE, MIDDLE = 360, 64, 234.75         # a strip of a half-size picture, and the player's column in it
GPU = "cuda"


class Spot(nn.Module):
    """A strip goes in. For both players comes out how likely its centre is in every second row, and at the end: nowhere."""
    def __init__(self, c=24):
        super().__init__()
        def step(a, b, s, d=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, (d, 1), (d, 1), bias=False), nn.BatchNorm2d(b), nn.ReLU(True))
        self.body = nn.Sequential(step(3, c, 2), step(c, c * 2, (1, 2)), step(c * 2, c * 2, 1, 2), step(c * 2, c * 3, (1, 2), 2),
                                  step(c * 3, c * 3, 1, 4), step(c * 3, c * 4, (1, 2), 4), step(c * 4, c * 4, 1, 2))
        self.row = nn.Conv2d(c * 4, 2, (1, WIDE // 16))
        self.none = nn.Linear(c * 4, 2)

    def forward(self, x):
        h = self.body(x)
        return torch.cat([self.row(h).flatten(2), self.none(h.amax((2, 3)))[:, :, None]], 2)


def backgrounds(folders):
    files = [f for d in folders for f in sorted(Path(d).glob("*.jpg"))]
    out = torch.empty(len(files), 3, HIGH, 640, dtype=torch.uint8, device=GPU)
    for i, f in enumerate(files):
        p = cv2.imread(str(f))
        if p.shape[0] != HIGH:
            p = cv2.resize(p, (640, HIGH), interpolation=cv2.INTER_AREA)
        out[i] = torch.from_numpy(p).to(GPU).permute(2, 0, 1)
    return out


class Maker:
    def __init__(self, pictures):
        self.pictures = pictures
        looks = [whole(m) for m in range(5)] + [whole(m, CYAN, GREEN) for m in range(5)]     # the second player's colours are swapped
        art = np.stack([cv2.resize(p, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA) for p in looks]) / 255
        self.art = torch.from_numpy(art).float().to(GPU).permute(0, 3, 1, 2)

    def strips(self, n):
        r = lambda *s: torch.rand(*s, device=GPU)
        i = torch.randint(len(self.pictures), (n,), device=GPU)
        c = 32 + r(n) * 576
        c = torch.where((c - MIDDLE).abs() < 62, 330 + r(n) * 270, c).long()
        cols = (c[:, None] + torch.arange(-32, 32, device=GPU)).clamp(0, 639)
        x = self.pictures[i[:, None], :, :, cols].permute(0, 2, 3, 1).float() / 255      # n, 3, rows, columns
        x = torch.where((r(n) < 0.5)[:, None, None, None], x.flip(3), x)
        swap = r(n) < 0.5                                                                  # other colours for half of them
        mix = torch.argsort(r(n, 3), 1)
        x = torch.where(swap[:, None, None, None], x.gather(1, mix[:, :, None, None].expand_as(x)), x)
        green = (r(n) < 0.15)[:, None, None, None]                                         # and some much like the player's own
        tint = torch.stack([r(n) * 0.5, 0.75 + 0.25 * r(n), r(n) * 0.6], 1)[:, :, None, None]
        x = torch.where(green, x.mean(1, keepdim=True).clamp(0, 1) * 0.6 * tint + tint * 0.4, x)
        return x * (0.6 + 0.6 * r(n))[:, None, None, None]

    def paste(self, x, mode, row, angle, size, flip, dx, strength):
        n, h, w = len(x), HIGH * 2, WIDE * 2                                                # drawn at double size, then halved
        yy, xx = torch.meshgrid(torch.arange(h, device=GPU) + 0.5, torch.arange(w, device=GPU) + 0.5, indexing="ij")
        X, Y = xx[None] / 2 - 32 - dx[:, None, None], yy[None] / 2 - row[:, None, None]     # half-size pixels from its centre
        cos, sin = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
        u, v = X * cos + Y * sin, (-X * sin + Y * cos) * flip[:, None, None]
        k = 4 / 1.125 / (SIZE / 2) / size[:, None, None]
        p = F.grid_sample(self.art[mode], torch.stack([u * k, v * k], 3), align_corners=False)
        p = F.avg_pool2d(p, 2) * strength[:, None, None, None]
        return x * (1 - p[:, 3:]) + p[:, :3]

    def batch(self, n):
        r = lambda *s: torch.rand(*s, device=GPU)
        x = self.strips(n)
        mode = torch.multinomial(torch.tensor([3., 2, 2, 2, 1.5], device=GPU), n, True)
        row, size, flip = 12 + r(n) * 330, torch.where(r(n) < 0.3, 0.6, 1.0), torch.where(r(n) < 0.35, -1.0, 1.0)
        free = (mode == 0) | (mode == 2)
        angle = torch.where(free, r(n) * 2 * math.pi, (r(n) - 0.5) * torch.where(mode == 4, 2.4, 1.5))
        angle = torch.where((mode == 0) & (r(n) < 0.35), torch.zeros_like(angle), angle)
        angle = torch.where((mode == 3) & (r(n) < 0.6), angle * 0.1, angle)
        for k in range(3):                                                                  # its fading copies behind it
            ghost = (r(n) < 0.3) * (0.15 + 0.3 * r(n))
            x = self.paste(x, mode, row + (r(n) - 0.5) * 40, angle, size, flip, -(12 + 22 * r(n)), ghost)
        two = r(n) < 0.3                                                                    # a second player, often of the same kind
        other = torch.where(r(n) < 0.6, mode, torch.randint(5, (n,), device=GPU))
        row2 = torch.where(r(n) < 0.5, 12 + r(n) * 330, (row + torch.randn(n, device=GPU) * 50).clamp(12, 342))
        angle2 = torch.where((other == 0) | (other == 2), r(n) * 2 * math.pi, (r(n) - 0.5) * 1.5)
        angle2 = torch.where(r(n) < 0.35, torch.zeros_like(angle2), angle2)
        x = self.paste(x, other + 5, row2, angle2, size, torch.where(r(n) < 0.5, -1.0, 1.0), (r(n) - 0.5) * 3, two.float())
        there = r(n) < 0.88
        x = self.paste(x, mode, row, angle, size, flip, (r(n) - 0.5) * 3, there.float())
        x = self.sparks(x, row)
        light = (r(n) < 0.12)[:, None, None, None] * r(n)[:, None, None, None] * 0.55      # flashes
        x = x * (1 - light) + light * r(n, 3)[:, :, None, None].clamp(0.5, 1)
        x = (x + (r(n)[:, None, None, None] * 0.03) * torch.randn_like(x)).clamp(0, 1)
        return x, torch.stack([torch.where(there, row, torch.full_like(row, -1)), torch.where(two, row2, torch.full_like(row, -1))], 1)

    def sparks(self, x, row):
        """Small squares and rings that fly about near the player, in front of it too."""
        n = len(x)
        r = lambda *s: torch.rand(*s, device=GPU)
        yy, xx = torch.arange(HIGH, device=GPU)[None, :, None] + 0.5, torch.arange(WIDE, device=GPU)[None, None] + 0.5
        for k in range(8):
            cy, cx, half = row + torch.randn(n, device=GPU) * 16, r(n) * WIDE, 0.8 + r(n) * 2.5
            on = ((yy - cy[:, None, None]).abs() < half[:, None, None]) & ((xx - cx[:, None, None]).abs() < half[:, None, None])
            on = on & (r(n) < 0.35)[:, None, None]
            x = torch.where(on[:, None], r(n, 3).clamp(0.3, 1)[:, :, None, None], x)
        far = torch.hypot(yy - (row + torch.randn(n, device=GPU) * 10)[:, None, None], xx - 32 - ((r(n) - 0.5) * 30)[:, None, None])
        ring = ((far - (10 + r(n) * 40)[:, None, None]).abs() < 0.8) & (r(n) < 0.25)[:, None, None]
        return torch.where(ring[:, None], x * 0.4 + 0.6, x)


def places(out):
    """The likeliest row (half-size pixels) and how sure it is."""
    body = out.softmax(2)[..., :-1]
    at = body.argmax(2, keepdim=True)
    near = (at + torch.arange(-3, 4, device=out.device)).clamp(0, body.shape[2] - 1)
    w = body.gather(2, near)
    return (w * (near * 2 + 1)).sum(2) / w.sum(2), w.sum(2)


def teach(folders, minutes, seed=0, size=192):
    torch.manual_seed(seed)
    maker, net = Maker(backgrounds(folders)), Spot().to(GPU)
    best = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.01)
    rows, begin, k = torch.arange(HIGH // 2, device=GPU) * 2 + 1.0, time.time(), 0
    while (gone := (time.time() - begin) / 60 / minutes) < 1:
        for g in best.param_groups:
            g["lr"] = 3e-3 * min(1, k / 200) * (0.5 + 0.5 * math.cos(math.pi * gone)) + 1e-5
        x, row = maker.batch(size)
        want = torch.exp(-((rows - row[..., None]) / 1.5) ** 2 / 2) * (row >= 0)[..., None]
        want = torch.cat([want / want.sum(2, keepdim=True).clamp(1e-6), (row < 0).float()[..., None]], 2)
        with torch.autocast(GPU, torch.bfloat16):
            out = net(x)
        loss = -(want * out.float().log_softmax(2)).sum(2).mean()
        best.zero_grad(); loss.backward(); best.step()
        k += 1
        if k % 500 == 0:
            at, sure = places(out.float()); ok, right = row >= 0, ((at - row).abs() < 1) & (sure > 0.5)
            print(f"{gone:.0%} step {k} loss {loss.item():.3f} first/second found within 2 pixels",
                  *(f"{right[ok[:, i], i].float().mean().item():.1%} (made up {((sure > 0.5) & ~ok)[:, i].float().mean().item():.1%})" for i in (0, 1)), flush=True)
    return net.eval(), maker


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("folders", nargs="+")
    a.add_argument("--minutes", type=float, default=4); a.add_argument("--look", default="")
    a = a.parse_args()
    if a.look:
        x, row = Maker(backgrounds(a.folders[:1])).batch(36)
        cv2.imwrite(a.look, (x.permute(2, 0, 3, 1).flatten(1, 2) * 255).cpu().numpy().astype(np.uint8))
        print(row.round().int().tolist())
    else:
        net, _ = teach(a.folders, a.minutes)
        torch.save(net.state_dict(), a.out)
