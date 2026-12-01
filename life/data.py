"""Game of Life data: the exact rule, plus random board generation.

Boards are float tensors of shape (B, 1, H, W) with values in {0, 1}.
The world is a torus (edges wrap around), which keeps the rule purely local.
"""
import torch
import torch.nn.functional as F

_KERNEL = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def life_step(x: torch.Tensor) -> torch.Tensor:
    """One exact Game of Life step. Alive next step iff 3 neighbors, or alive with 2."""
    k = _KERNEL.to(x.device, x.dtype)
    n = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), k)  # neighbor counts
    nxt = (n == 3) | ((x == 1) & (n == 2))
    return nxt.to(x.dtype)


def random_boards(batch, size, density_range=(0.2, 0.5), device="cpu", generator=None):
    """Random boards; each board gets its own density drawn uniformly from density_range.

    If you pass a generator, it must live on the same device as `device`
    (use a CPU generator with device="cpu" for fixed test sets).
    """
    lo, hi = density_range
    d = torch.rand(batch, 1, 1, 1, device=device, generator=generator) * (hi - lo) + lo
    return (torch.rand(batch, 1, size, size, device=device, generator=generator) < d).float()


def rollout(x: torch.Tensor, steps: int):
    """Ground-truth trajectory: list of `steps` successive boards after x."""
    out = []
    for _ in range(steps):
        x = life_step(x)
        out.append(x)
    return out
