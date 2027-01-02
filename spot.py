"""Finds the player's height in the picture with the small network of teach_spot.py, on the graphics card."""
from pathlib import Path

import numpy as np
import torch

from teach_spot import GPU, Spot, places

FILE = Path(__file__).parent / "data" / "spot.pt"
LEFT = 406                          # the strip's first column in the full picture; 128 columns, the player's in the middle
SURE = 0.5


class Finder:
    def __init__(self, file=FILE):
        self.net = Spot().to(GPU)
        self.net.load_state_dict(torch.load(file, map_location=GPU))
        self.net = self.net.eval().to(memory_format=torch.channels_last)
        for _ in range(20):         # the first ones are slow
            self(np.zeros((720, 1280, 4), np.uint8))

    @torch.inference_mode()
    def __call__(self, f):
        """The rows of both players' centres in a full picture, or None, and how sure it is of them."""
        x = torch.from_numpy(np.ascontiguousarray(f[:, LEFT:LEFT + 128, :3])).to(GPU).permute(2, 0, 1)[None].float() / 255
        at, sure = places(self.net(torch.nn.functional.avg_pool2d(x, 2).to(memory_format=torch.channels_last)))
        at, sure = torch.stack([at[0], sure[0]]).tolist()
        return [a * 2 - 0.5 if s > SURE else None for a, s in zip(at, sure)], sure
