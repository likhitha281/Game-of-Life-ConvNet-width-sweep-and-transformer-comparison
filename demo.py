"""Live-demo visuals: true Game of Life vs a solved network vs a stuck network.

python demo.py                                   # defaults: runs/sweep/w8_s0 (solved) vs runs/sweep/w4_s8 (stuck)
python demo.py --seed 5 --density 0.35 --gif     # different board, also save an animated rollout
Writes figures/demo_step.png, figures/demo_rollout.png (and figures/demo_rollout.gif with --gif).
Errors are drawn in red. Alive = black, dead = white.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from life.data import life_step, random_boards
from life.models import LifeConvNet

p = argparse.ArgumentParser()
p.add_argument("--good", default="runs/sweep/w8_s0")
p.add_argument("--bad", default="runs/sweep/w4_s8")
p.add_argument("--size", type=int, default=32)
p.add_argument("--density", type=float, default=0.3)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--steps", type=int, default=12)
p.add_argument("--gif", action="store_true")
a = p.parse_args()


def load(d):
    d = Path(d)
    r = json.loads((d / "result.json").read_text())
    m = LifeConvNet(r["width"], r["hidden_layers"])
    m.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return m.eval(), f"width {r['width']}, seed {r['seed']}"


def rgb(board, truth=None):
    """board (H,W) in {0,1}; cells that differ from truth are red."""
    img = np.where(board[..., None] > 0, 0.0, 1.0) * np.ones(3)
    if truth is not None:
        img[board != truth] = [0.9, 0.1, 0.1]
    return img


@torch.no_grad()
def step(m, x):
    return (m(x) > 0).float()


good, good_name = load(a.good)
bad, bad_name = load(a.bad)
g = torch.Generator().manual_seed(a.seed)
x0 = random_boards(1, a.size, (a.density, a.density), generator=g)

# ---- Figure 1: one step ----
true1, g1, b1 = life_step(x0), step(good, x0), step(bad, x0)
acc = lambda p_: (p_ == true1).float().mean().item()
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
panels = [(rgb(x0[0, 0].numpy()), "board now"),
          (rgb(true1[0, 0].numpy()), "true next board (the rule)"),
          (rgb(g1[0, 0].numpy(), true1[0, 0].numpy()), f"solved net ({good_name})\n{acc(g1):.1%} cells right"),
          (rgb(b1[0, 0].numpy(), true1[0, 0].numpy()), f"stuck net ({bad_name})\n{acc(b1):.1%} cells right")]
for ax, (img, title) in zip(axes, panels):
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
Path("figures").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("figures/demo_step.png", dpi=200)
print(f"saved figures/demo_step.png (solved {acc(g1):.1%}, stuck {acc(b1):.1%} cells right)")

# ---- Rollout: networks feed on their own predictions ----
truth, pg, pb = [x0], [x0], [x0]
for _ in range(a.steps):
    truth.append(life_step(truth[-1]))
    pg.append(step(good, pg[-1]))
    pb.append(step(bad, pb[-1]))
cols = [i for i in (0, 1, 2, 4, 8, a.steps) if i <= a.steps]
cols = sorted(set(cols))
fig, axes = plt.subplots(3, len(cols), figsize=(2.1 * len(cols), 6.6))
rows = [("true rule", truth, False), ("solved net", pg, True), ("stuck net", pb, True)]
for r, (name, seq, cmp_) in enumerate(rows):
    for c, t in enumerate(cols):
        ax = axes[r, c]
        ax.imshow(rgb(seq[t][0, 0].numpy(), truth[t][0, 0].numpy() if cmp_ else None), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(f"step {t}", fontsize=9)
        if c == 0:
            ax.set_ylabel(name, fontsize=10)
fig.tight_layout()
fig.savefig("figures/demo_rollout.png", dpi=200)
print("saved figures/demo_rollout.png")

if a.gif:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    ims = []
    for ax, (name, seq, cmp_) in zip(axes, rows):
        ims.append(ax.imshow(rgb(seq[0][0, 0].numpy()), interpolation="nearest"))
        ax.set_title(name, fontsize=10); ax.axis("off")
    def update(t):
        for im, (name, seq, cmp_) in zip(ims, rows):
            im.set_data(rgb(seq[t][0, 0].numpy(), truth[t][0, 0].numpy() if cmp_ else None))
        fig.suptitle(f"step {t}", fontsize=11)
        return ims
    FuncAnimation(fig, update, frames=a.steps + 1).save("figures/demo_rollout.gif", writer=PillowWriter(fps=2))
    print("saved figures/demo_rollout.gif")
