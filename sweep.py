"""Width x seed sweep. Resumable: finished runs are skipped.

python sweep.py --widths 1 2 3 4 8 16 32 64 --seeds 0 1 2 --steps 5000
"""
import argparse
from pathlib import Path

from train import run

p = argparse.ArgumentParser()
p.add_argument("--widths", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16, 32, 64])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--hidden_layers", type=int, default=1)
a = p.parse_args()

for w in a.widths:
    for s in a.seeds:
        out = Path(f"runs/sweep/w{w}_s{s}")
        if (out / "result.json").exists():
            print("skip", out)
            continue
        run(width=w, hidden_layers=a.hidden_layers, steps=a.steps, seed=s, out_dir=str(out))
