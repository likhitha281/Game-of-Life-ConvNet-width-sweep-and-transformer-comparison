"""Train the cell-token transformer on Game of Life.

python train_transformer.py --steps 5000 --train_size 16 --pos sin
Outputs: runs/transformer/<pos>_s<seed>/result.json (+ model.pt)
Note: attention cost grows with (board cells)^2, so train on 16x16 and test on 16/32.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from life.data import life_step, random_boards
from life.models import count_params
from life.transformer import LifeTransformer
from train import get_device


@torch.no_grad()
def evaluate(model, size, density, n=256, seed=123, device="cpu", chunk=32):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    xs = random_boards(n, size, (density, density), generator=g)
    cells = boards = 0.0
    for i in range(0, n, chunk):
        x = xs[i:i + chunk].to(device)
        ok = (model(x) > 0).float() == life_step(x)
        cells += ok.float().mean().item() * len(x)
        boards += ok.flatten(1).all(1).float().sum().item()
    model.train()
    return cells / n, boards / n


def run(d_model=64, heads=4, layers=3, pos="sin", steps=5000, batch=64, lr=1e-3,
        warmup=300, train_size=16, density_lo=0.2, density_hi=0.5, seed=0,
        out_dir=None, device=None, log_every=250, verbose=True, local=False, radius=1):
    device = device or get_device()
    tag = pos + (("_local" + ("" if radius == 1 else f"_r{radius}")) if local else "")
    out_dir = out_dir or f"runs/transformer/{tag}_s{seed}"
    torch.manual_seed(seed)
    model = LifeTransformer(d_model, heads, layers, pos=pos, local=local, radius=radius).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    mid, history, t0 = (density_lo + density_hi) / 2, [], time.time()

    for step in range(1, steps + 1):
        x = random_boards(batch, train_size, (density_lo, density_hi), device=device)
        loss = F.binary_cross_entropy_with_logits(model(x), life_step(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            cell, board = evaluate(model, train_size, mid, n=128, device=device)
            history.append(dict(step=step, loss=loss.item(), val_cell=cell, val_board=board))
            if verbose:
                print(f"transformer pos={pos} local={local} step {step:>6} loss {loss.item():.4f} "
                      f"cell {cell:.4f} board {board:.3f} ({time.time()-t0:.0f}s)", flush=True)

    grid = {}
    for size in (16, 32):
        for dens in (0.1, 0.3, 0.5, 0.7):
            cell, board = evaluate(model, size, dens, device=device)
            grid[f"{size}_{dens}"] = dict(cell=cell, board=board)
    result = dict(model="transformer", pos=pos, local=local, radius=radius if local else None, d_model=d_model, heads=heads, layers=layers,
                  seed=seed, steps=steps, params=count_params(model), history=history,
                  grid=grid, train_size=train_size)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    torch.save(model.state_dict(), out / "model.pt")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--pos", default="sin", choices=["sin", "none"])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--radius", type=int, default=None, help="local attention radius (implies --local): 0=self only, 1=3x3, 2=5x5, ...")
    p.add_argument("--local", action="store_true", help="attention limited to each cell's 3x3 neighborhood")
    a = p.parse_args()
    r = run(a.d_model, a.heads, a.layers, a.pos, a.steps, a.batch, a.lr,
            train_size=a.train_size, seed=a.seed, out_dir=a.out_dir,
            local=a.local or a.radius is not None, radius=a.radius if a.radius is not None else 1)
    print("16x16 @0.3 board acc:", r["grid"]["16_0.3"]["board"],
          "| 32x32 @0.3 board acc:", r["grid"]["32_0.3"]["board"])
