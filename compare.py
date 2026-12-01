"""Compare learning curves and generalization of ConvNet vs transformer runs.

python compare.py runs/conv16_w8/result.json runs/transformer/sin_s0/result.json runs/transformer/none_s0/result.json
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
print(f"{'run':<28} {'params':>8} {'train-size @0.3':>16} {'32x32 @0.3':>11} {'32x32 @0.7':>11}")
for path in sys.argv[1:]:
    r = json.loads(Path(path).read_text())
    name = Path(path).parent.name
    h = r["history"]
    ax.plot([e["step"] for e in h], [e["val_board"] for e in h], marker="o", ms=3, label=name)
    ts = r["train_size"]
    g = r["grid"]
    print(f"{name:<28} {r['params']:>8} {g.get(f'{ts}_0.3', {}).get('board', float('nan')):>16.3f} "
          f"{g['32_0.3']['board']:>11.3f} {g['32_0.7']['board']:>11.3f}")
ax.set_xlabel("training step")
ax.set_ylabel("whole-board accuracy (train-size boards)")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("figures/compare.png", dpi=200)
print("saved figures/compare.png")
