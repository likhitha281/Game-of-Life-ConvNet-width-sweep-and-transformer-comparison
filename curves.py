"""Training curves for every seed at one width: solved seeds vs stuck seeds.

python curves.py --width 3     -> figures/curves_w3.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--width", type=int, default=3)
a = p.parse_args()

runs = [json.loads(f.read_text()) for f in sorted(Path("runs/sweep").glob(f"w{a.width}_s*/result.json"))]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
n_ok = 0
for r in runs:
    ok = r["grid"]["32_0.3"]["board"] > 0.99
    n_ok += ok
    c, al = ("tab:green", 0.8) if ok else ("tab:red", 0.8)
    st = [e["step"] for e in r["history"]]
    ax1.plot(st, [e["loss"] for e in r["history"]], color=c, alpha=al, lw=1)
    ax2.plot(st, [e["val_cell"] for e in r["history"]], color=c, alpha=al, lw=1)
ax1.set_yscale("log"); ax1.set_xlabel("training step"); ax1.set_ylabel("training loss (last batch)")
ax2.set_xlabel("training step"); ax2.set_ylabel("per-cell accuracy (validation)")
fig.suptitle(f"width {a.width}: {n_ok}/{len(runs)} seeds solved (green) vs stuck (red)")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/curves_w{a.width}.png", dpi=200)
print(f"saved figures/curves_w{a.width}.png ({n_ok}/{len(runs)} solved)")
