"""Summarize all transformer runs across seeds (mean, std, min-max) and plot them.

python summarize_transformers.py        # reads runs/transformer/*/result.json -> figures/transformer_seeds.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

groups = defaultdict(list)
for f in sorted(Path("runs/transformer").glob("*/result.json")):
    r = json.loads(f.read_text())
    name = f"pos={r['pos']}" + (", local attention" if r.get("local") else ", global attention")
    groups[name].append(r)
if not groups:
    raise SystemExit("No runs found in runs/transformer/")

keys = [("16_0.3", "16x16 @0.3"), ("32_0.3", "32x32 @0.3 (unseen size)"), ("32_0.7", "32x32 @0.7 (unseen size+density)")]
print(f"{'config':<34}{'seeds':>6}  " + "  ".join(f"{lab[:11]:>22}" for _, lab in keys))
for name, rs in groups.items():
    cells = []
    for k, _ in keys:
        b = np.array([r["grid"][k]["board"] for r in rs])
        cells.append(f"{b.mean():.3f} +/- {b.std():.3f} [{b.min():.2f}-{b.max():.2f}]")
    print(f"{name:<34}{len(rs):>6}  " + "  ".join(f"{c:>22}" for c in cells))
print("(numbers are whole-board accuracy; [min-max] over seeds)")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
names = list(groups)
for ax, (k, lab) in zip(axes, keys[:2]):
    for i, name in enumerate(names):
        b = [r["grid"][k]["board"] for r in groups[name]]
        ax.scatter([i] * len(b), b, s=60, alpha=0.8)
        ax.hlines(np.mean(b), i - 0.25, i + 0.25, color="k")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(", ", "\n") for n in names], fontsize=8)
    ax.set_title(lab, fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("whole-board accuracy (each dot = one seed)")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/transformer_seeds.png", dpi=200)
print("saved figures/transformer_seeds.png")
