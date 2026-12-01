"""Train a ConvNet to predict the next Game of Life board.

Quick start:   python train.py --width 8 --steps 5000
Outputs:       runs/<name>/result.json  and  runs/<name>/model.pt
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from life.data import life_step, random_boards
from life.models import LifeConvNet, count_params


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def predict(model, x):
    return (model(x) > 0).float()


@torch.no_grad()
def evaluate(model, size, density, n=512, seed=123, device="cpu"):
    """Per-cell accuracy and strict whole-board accuracy on a fixed test set."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    x = random_boards(n, size, (density, density), generator=g).to(device)
    y = life_step(x)
    correct = predict(model, x) == y
    cell = correct.float().mean().item()
    board = correct.flatten(1).all(1).float().mean().item()
    model.train(was_training)
    return cell, board


@torch.no_grad()
def rollout_eval(model, size=32, density=0.3, steps=10, n=256, seed=321, device="cpu"):
    """Feed the model its own predictions; whole-board accuracy vs the true trajectory per step."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    truth = random_boards(n, size, (density, density), generator=g).to(device)
    pred = truth.clone()
    acc = []
    for _ in range(steps):
        truth = life_step(truth)
        pred = predict(model, pred)
        acc.append((pred == truth).flatten(1).all(1).float().mean().item())
    model.train(was_training)
    return acc


def run(width=8, hidden_layers=1, steps=5000, batch=64, lr=1e-3, train_size=32,
        density_lo=0.2, density_hi=0.5, seed=0, out_dir="runs/default",
        device=None, log_every=250, verbose=True):
    device = device or get_device()
    torch.manual_seed(seed)
    model = LifeConvNet(width, hidden_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mid = (density_lo + density_hi) / 2
    history, t0 = [], time.time()

    for step in range(1, steps + 1):
        x = random_boards(batch, train_size, (density_lo, density_hi), device=device)
        loss = F.binary_cross_entropy_with_logits(model(x), life_step(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            cell, board = evaluate(model, train_size, mid, device=device)
            history.append(dict(step=step, loss=loss.item(), val_cell=cell, val_board=board))
            if verbose:
                print(f"w={width} seed={seed} step {step:>6} loss {loss.item():.4f} "
                      f"cell {cell:.4f} board {board:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # Final generalization grid: board sizes x densities (some outside the training range)
    grid = {}
    for size in (32, 64, 128):
        for dens in (0.1, 0.3, 0.5, 0.7):
            cell, board = evaluate(model, size, dens, device=device)
            grid[f"{size}_{dens}"] = dict(cell=cell, board=board)

    result = dict(width=width, hidden_layers=hidden_layers, seed=seed, steps=steps,
                  params=count_params(model), history=history, grid=grid,
                  rollout=rollout_eval(model, device=device),
                  train_density=[density_lo, density_hi], train_size=train_size)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    torch.save(model.state_dict(), out / "model.pt")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--hidden_layers", type=int, default=1)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train_size", type=int, default=32)
    p.add_argument("--density_lo", type=float, default=0.2)
    p.add_argument("--density_hi", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    out_dir = a.out_dir or f"runs/conv_w{a.width}_s{a.seed}"
    r = run(a.width, a.hidden_layers, a.steps, a.batch, a.lr, a.train_size,
            a.density_lo, a.density_hi, a.seed, out_dir)
    print("final 32x32 @0.3 whole-board acc:", r["grid"]["32_0.3"]["board"])
