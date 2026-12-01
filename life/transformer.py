"""Transformer for Game of Life: every cell is a token, full self-attention over the board.

Unlike the ConvNet, nothing here is built in about *which* cells are neighbors.
The model only knows positions through the positional encoding (pos="sin"), or not at all (pos="none").
"""
import math

import torch
import torch.nn as nn


def sincos_2d(h, w, d, device):
    """2D sinusoidal positional encoding, shape (h*w, d). d must be divisible by 4."""
    assert d % 4 == 0
    q = d // 4
    freqs = torch.exp(-math.log(10000.0) * torch.arange(q, device=device) / q)
    ys = torch.arange(h, device=device).float()[:, None] * freqs[None]
    xs = torch.arange(w, device=device).float()[:, None] * freqs[None]
    ey = torch.cat([ys.sin(), ys.cos()], -1)  # (h, 2q)
    ex = torch.cat([xs.sin(), xs.cos()], -1)  # (w, 2q)
    pe = torch.cat([ey[:, None, :].expand(h, w, -1), ex[None, :, :].expand(h, w, -1)], -1)
    return pe.reshape(h * w, d)


class LifeTransformer(nn.Module):
    def __init__(self, d_model=64, heads=4, layers=3, ff=256, pos="sin"):
        super().__init__()
        assert pos in ("sin", "none")
        self.d_model, self.pos = d_model, pos
        self.embed = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (B,1,H,W) -> logits (B,1,H,W)
        B, _, H, W = x.shape
        t = self.embed(x.flatten(2).transpose(1, 2))  # (B, H*W, d)
        if self.pos == "sin":
            t = t + sincos_2d(H, W, self.d_model, x.device)
        t = self.enc(t)
        return self.out(t).transpose(1, 2).reshape(B, 1, H, W)
