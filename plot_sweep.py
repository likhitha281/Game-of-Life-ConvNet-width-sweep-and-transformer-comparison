"""Plot whole-board accuracy vs width (mean +/- std over seeds) from runs/sweep."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

by_w = defaultdict(list)
for f in Path("runs/sweep").glob("*/result.json"):
    r = json.loads(f.read_text())
    by_w[r["width"]].append(r)

widths = sorted(by_w)
fig, ax = plt.subplots(figsize=(6, 4))
for key, label in [("32_0.3", "32x32, density 0.3 (in-distribution)"),
                   ("128_0.3", "128x128, density 0.3 (larger board)"),
                   ("32_0.7", "32x32, density 0.7 (unseen density)")]:
    m = np.array([np.mean([r["grid"][key]["board"] for r in by_w[w]]) for w in widths])
    s = np.array([np.std([r["grid"][key]["board"] for r in by_w[w]]) for w in widths])
    ax.errorbar(widths, m, yerr=s, marker="o", capsize=3, label=label)
ax.set_xscale("log", base=2)
ax.set_xlabel("channels (width)")
ax.set_ylabel("whole-board accuracy")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("figures/width_sweep.png", dpi=200)
print("saved figures/width_sweep.png")
