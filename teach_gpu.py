"""Bigger eyes for the second AI, trained and run on the graphics card (needs PyTorch).

    python teach_gpu.py --hold 490078 150245 --minutes 4 --out eyes_gpu.pt

The small network in see.py judges one spot at a time. This one looks at the whole picture at
twice the detail, so it also sees what a spot belongs to. It gives the same labels for the same
spots as see.py, and learns from the same recordings.
"""
import argparse
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import draw
from see import COLS, NAMES, ROWS, ready
from teach import prepare

HERE = Path(__file__).parent


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Eyes(nn.Module):
    """Looks at the picture at four sizes, and puts what it finds together again."""

    def __init__(self, n=32, kinds=len(NAMES)):
        super().__init__()
        self.n = n
        self.a, self.b = block(3, n, 2), block(n, 2 * n, 2)
        self.c, self.d = block(2 * n, 4 * n, 2), block(4 * n, 6 * n, 2)
        self.up1, self.up2 = block(10 * n, 4 * n), block(6 * n, 3 * n)
        self.out = nn.Conv2d(3 * n, kinds, 1)

    def forward(self, x):
        """x: pictures as (many, 3, rows, columns), 0 to 1."""
        x = x - x.mean((1, 2, 3), keepdim=True)
        x = x / (x.std((1, 2, 3), keepdim=True) + 0.05)
        b = self.b(self.a(x))
        c = self.c(b)
        d = self.d(c)
        c = self.up1(torch.cat([c, F.interpolate(d, size=c.shape[2:], mode="nearest")], 1))
        b = self.up2(torch.cat([b, F.interpolate(c, size=b.shape[2:], mode="nearest")], 1))
        return self.out(b)[:, :, :len(ROWS), :len(COLS)]


class Seer:
    """The trained eyes, used like see.Net while playing."""

    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        kinds = len(d["net"]["out.bias"])
        self.more = len(NAMES) - kinds          # labels that older eyes have not learned
        self.net = Eyes(d["size"], kinds)
        self.net.load_state_dict(d["net"])
        self.net = self.net.cuda().half().eval().to(memory_format=torch.channels_last)
        self.scan(np.zeros((360, 640, 3), np.uint8))

    @torch.inference_mode()
    def scan(self, picture):
        """How likely every label is at every spot of a picture: (spots, labels), as logarithms."""
        x = torch.from_numpy(ready(picture).copy()).cuda()[None].permute(0, 3, 1, 2)
        x = (x.float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            z = self.net(x)[0]
        p = z.float().flatten(1).T.log_softmax(1)
        return (F.pad(p, (0, self.more), value=-20.0) if self.more else p).cpu().numpy()


def fetch(path):
    """Pictures and labels from a file straight to the graphics card, without needing much other memory."""
    out = []
    with zipfile.ZipFile(path) as z:
        for key in "xy":
            with z.open(key + ".npy") as f:
                np.lib.format.read_magic(f)
                shape, _, kind = np.lib.format.read_array_header_1_0(f)
                t, size = torch.empty(shape, dtype=torch.uint8, device="cuda"), int(np.prod(shape[1:]))
                assert kind == np.uint8
                for i in range(0, shape[0], 256):
                    n = min(256, shape[0] - i)
                    t[i:i + n] = torch.frombuffer(bytearray(f.read(n * size)), dtype=torch.uint8).view(n, *shape[1:]).cuda()
                out.append(t)
    return out


def change(x, y):
    """Different colours, brightness and noise, so that it learns shapes instead of one level's look."""
    n = len(x)
    gain = 1 + 0.6 * (torch.rand(n, 3, 1, 1, device=x.device) - 0.5)
    x = x * gain + 0.3 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
    plain = ~(y > 2).flatten(1).any(1)                  # portals and orbs are known by their colour
    for i in torch.nonzero(plain & (torch.rand(n, device=x.device) < 0.6)).flatten().tolist():
        x[i] = x[i][torch.randperm(3, device=x.device)]
        if torch.rand(1).item() < 0.3:
            x[i] = 1 - x[i]
    return x + 0.05 * torch.rand(1, device=x.device) * torch.randn_like(x)


@torch.no_grad()
def exam(net, x, y):
    net.eval()
    q = torch.cat([net(x[i:i + 64].permute(0, 3, 1, 2).float() / 255).argmax(1) for i in range(0, len(x), 64)])
    net.train()
    return score(q.cpu().numpy(), y.cpu().numpy())


def score(q, y):
    """For every kind: how much of it was found, and how much of what was found is right."""
    return " ".join(f"{NAMES[c]} {100 * (q[y == c] == c).mean():.0f}/{100 * (y[q == c] == c).mean() if (q == c).any() else 0:.0f}"
                    for c in range(len(NAMES)) if (y == c).sum() > 20)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--hold", type=int, nargs="*", default=[])
    a.add_argument("--minutes", type=float, default=4)
    a.add_argument("--size", type=int, default=32, help="width of the network")
    a.add_argument("--rare", type=float, default=0.25, help="how much more rare things count")
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--drawn", type=int, default=0, help="also learn from this many pictures drawn by draw.py")
    a.add_argument("--disguised", type=int, default=0, help="and from this many where blocks and spikes have other looks")
    a.add_argument("--mix", type=float, default=0.5, help="how much of the time it looks at those")
    a.add_argument("--out", default="eyes_gpu.pt")
    a = a.parse_args()
    levels = sorted(int(p.stem) for p in (HERE / "data").glob("*.npz") if p.stem.isdigit())
    begin = time.time()
    with ProcessPoolExecutor(3) as pool:                # each one needs about 1.5 GB of memory
        list(pool.map(prepare, levels))
    print(f"pictures ready after {time.time() - begin:.0f} s", flush=True)
    torch.backends.cudnn.benchmark = True
    X, Y, test = [], [], {}
    for n in levels:
        x, y = fetch(HERE / "data" / "small" / f"{n}.npz")
        if n in a.hold:
            test[n] = x, y
        else:
            X.append(x), Y.append(y)
    # one part per level instead of joining them: that would need the memory twice
    sizes = np.array([len(x) for x in X])
    share = np.sqrt(sizes) / np.sqrt(sizes).sum()       # short levels count a little more
    extra = []
    for name, many, odd in (("drawn", a.drawn, 0.0), ("disguised", a.disguised, 1.0)):
        if not many:
            continue
        kept = HERE / "data" / "small" / f"{name}_{many}_{len(NAMES)}_{'_'.join(map(str, sorted(a.hold)))}.npz"
        if not kept.exists():
            np.savez(kept, **dict(zip("xy", draw.many(draw.layouts(a.hold), many, disguised=odd))))
        x, y = fetch(kept)
        X.append(x), Y.append(y), extra.append(len(x))
        print(f"{len(x)} {name} pictures ready after {time.time() - begin:.0f} s", flush=True)
    if extra:
        sizes, share = np.append(sizes, extra), np.append(share * (1 - a.mix), a.mix * np.array(extra) / sum(extra))
    count = sum(torch.bincount(y.flatten().long(), minlength=len(NAMES)).double() for y in Y)
    weight = (count.sum() / (count + 1)).pow(a.rare).float()
    weight = (weight / weight[1]).clamp(max=12)
    net = Eyes(a.size).cuda().to(memory_format=torch.channels_last)
    print(f"{sizes.sum()} pictures, {sum(p.numel() for p in net.parameters())} numbers in the network", flush=True)
    best = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    rng, begin, steps, seen = np.random.default_rng(0), time.time(), 0, 0
    while (gone := (time.time() - begin) / 60 / a.minutes) < 1:
        for g in best.param_groups:
            g["lr"] = 2e-3 * min(steps / 200 + 0.02, 1) * (0.5 + 0.5 * np.cos(np.pi * gone))
        pick = [(k, int(rng.integers(sizes[k]))) for k in rng.choice(len(X), a.batch, p=share)]
        x = torch.stack([X[k][i] for k, i in pick]).permute(0, 3, 1, 2).float().div_(255)
        y = torch.stack([Y[k][i] for k, i in pick]).long()
        x = change(x, y).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(net(x).float(), y, weight=weight, label_smoothing=0.02)
        best.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        steps, seen = steps + 1, seen + a.batch
        if steps % 500 == 0:
            print(f"  step {steps}, {seen / (time.time() - begin):.0f} pictures a second, loss {loss.item():.3f}", flush=True)
    torch.save({"size": a.size, "net": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}}, HERE / a.out)
    print(f"{steps} steps, {seen / (time.time() - begin):.0f} pictures a second. Found % / correct %:")
    for n, (x, y) in test.items():
        print(f"  level {n} (never seen): {exam(net, x, y)}")


if __name__ == "__main__":
    main()