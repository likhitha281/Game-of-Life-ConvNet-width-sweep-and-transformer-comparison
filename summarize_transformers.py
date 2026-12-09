"""Summarize all transformer runs across seeds, and plot the attention-radius sweep.

python summarize_transformers.py
Reads runs/transformer/*/result.json. Writes figures/transformer_seeds.png and figures/radius_sweep.png.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

runs = []
for f in sorted(Path("runs/transformer").glob("*/result.json")):
    r = json.loads(f.read_text())
    r["att"] = (r.get("radius") if r.get("radius") is not None else 1) if r.get("local") else "global"
    runs.append(r)
if not runs:
    raise SystemExit("No runs found in runs/transformer/")

label = lambda r: f"pos={r['pos']}, " + ("global attention" if r["att"] == "global" else f"local radius {r['att']}")
groups = defaultdict(list)
for r in runs:
    groups[label(r)].append(r)
order = sorted(groups, key=lambda n: (n.split(",")[0], 99 if "global" in n else int(n.split()[-1])))

keys = [("16_0.3", "16x16 @0.3"), ("32_0.3", "32x32 @0.3 (unseen size)"), ("32_0.7", "32x32 @0.7")]
print(f"{'config':<30}{'seeds':>6}  " + "  ".join(f"{lab[:11]:>24}" for _, lab in keys))
for name in order:
    cells = []
    for k, _ in keys:
        b = np.array([r["grid"][k]["board"] for r in groups[name]])
        cells.append(f"{b.mean():.3f} +/- {b.std():.3f} [{b.min():.2f}-{b.max():.2f}]")
    print(f"{name:<30}{len(groups[name]):>6}  " + "  ".join(f"{c:>24}" for c in cells))
print("(whole-board accuracy; [min-max] over seeds)")
Path("figures").mkdir(exist_ok=True)

# Figure 1: every config, one dot per seed
fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.4 * len(order)), 4.2), sharey=True)
for ax, (k, lab) in zip(axes, keys[:2]):
    for i, name in enumerate(order):
        b = [r["grid"][k]["board"] for r in groups[name]]
        ax.scatter([i] * len(b), b, s=60, alpha=0.8)
        ax.hlines(np.mean(b), i - 0.25, i + 0.25, color="k")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([n.replace(", ", "\n") for n in order], fontsize=7)
    ax.set_title(lab, fontsize=10); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
axes[0].set_ylabel("whole-board accuracy (each dot = one seed)")
fig.tight_layout(); fig.savefig("figures/transformer_seeds.png", dpi=200)
print("saved figures/transformer_seeds.png")

# Figure 2: attention radius sweep (x = how far a cell may attend; last = global)
radii = sorted({r["att"] for r in runs if r["att"] != "global"})
xs = radii + (["global"] if any(r["att"] == "global" for r in runs) else [])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (k, lab) in zip(axes, keys[:2]):
    for off, pos in zip((-0.08, 0.08), ("none", "sin")):
        means = []
        for xi, x in enumerate(xs):
            b = [r["grid"][k]["board"] for r in runs if r["pos"] == pos and r["att"] == x]
            if b:
                ax.scatter([xi + off] * len(b), b, s=45, alpha=0.7, color="C0" if pos == "none" else "C1")
                means.append((xi + off, np.mean(b)))
        if means:
            ax.plot(*zip(*means), color="C0" if pos == "none" else "C1", label=f"pos={pos}")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([("radius " + str(x) if x != "global" else "global") for x in xs], fontsize=8)
    ax.set_title(lab, fontsize=10); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
axes[0].set_ylabel("whole-board accuracy (dot = seed)"); axes[0].legend(fontsize=8)
fig.suptitle("How local must attention be? (radius 1 = 3x3 neighborhood)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/radius_sweep.png", dpi=200)
print("saved figures/radius_sweep.png")
