"""Analysis of the ConvNet sweep: summary table, rollout drift plot, learned 3x3 filters.

python analyze.py --filter_width 8
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--filter_width", type=int, default=8)
p.add_argument("--filter_seed", type=int, default=0)
a = p.parse_args()

by_w = defaultdict(list)
for f in Path("runs/sweep").glob("*/result.json"):
    r = json.loads(f.read_text())
    by_w[r["width"]].append(r)
widths = sorted(by_w)
Path("figures").mkdir(exist_ok=True)

# 1) Summary table
print(f"{'width':>5} {'params':>7} {'solved':>7} {'32@0.3':>7} {'128@0.3':>8} {'32@0.7':>7}")
for w in widths:
    rs = by_w[w]
    b = lambda k: np.mean([r["grid"][k]["board"] for r in rs])
    solved = sum(r["grid"]["32_0.3"]["board"] > 0.99 for r in rs)
    print(f"{w:>5} {rs[0]['params']:>7} {solved:>3}/{len(rs)}  {b('32_0.3'):>7.3f} {b('128_0.3'):>8.3f} {b('32_0.7'):>7.3f}")

# 2) Rollout drift: whole-board accuracy when the model feeds on its own predictions
fig, ax = plt.subplots(figsize=(6, 4))
for w in widths:
    m = np.mean([r["rollout"] for r in by_w[w]], axis=0)
    ax.plot(range(1, len(m) + 1), m, marker="o", ms=3, label=f"w={w}")
ax.set_xlabel("rollout step")
ax.set_ylabel("whole-board accuracy vs true trajectory")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/rollout.png", dpi=200)
print("saved figures/rollout.png")

# 3) Learned first-layer 3x3 filters
path = Path(f"runs/sweep/w{a.filter_width}_s{a.filter_seed}/model.pt")
wts = torch.load(path, map_location="cpu")["net.0.weight"].squeeze(1).numpy()  # (W,3,3)
n = min(len(wts), 16)
fig, axes = plt.subplots(1, n, figsize=(1.3 * n, 1.8))
axes = np.atleast_1d(axes)
vmax = np.abs(wts[:n]).max()
for i, ax in enumerate(axes):
    ax.imshow(wts[i], cmap="RdBu", vmin=-vmax, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"f{i}", fontsize=8)
fig.suptitle(f"first-layer 3x3 filters (width {a.filter_width}, seed {a.filter_seed})", fontsize=9)
fig.tight_layout()
fig.savefig("figures/filters.png", dpi=200)
print("saved figures/filters.png")
