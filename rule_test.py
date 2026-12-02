import itertools
import re
from pathlib import Path

import torch

from life.models import LifeConvNet


def make_all_neighborhoods():
    """Generate all 2^9 = 512 possible binary 3x3 neighborhoods."""
    patterns = []

    for bits in itertools.product([0.0, 1.0], repeat=9):
        grid = torch.tensor(bits, dtype=torch.float32).reshape(3, 3)
        patterns.append(grid)

    return torch.stack(patterns)


def true_center_state(grid):
    """Exact Conway next state for the center cell."""
    center = int(grid[1, 1].item())
    neighbors = int(grid.sum().item()) - center

    if center == 0 and neighbors == 3:
        return 1

    if center == 1 and neighbors in (2, 3):
        return 1

    return 0


def classify_rule(grid):
    """Describe which Game-of-Life rule applies."""
    center = int(grid[1, 1].item())
    neighbors = int(grid.sum().item()) - center

    if center == 0 and neighbors == 3:
        return "birth"

    if center == 1 and neighbors in (2, 3):
        return "survival"

    if center == 1 and neighbors < 2:
        return "underpopulation"

    if center == 1 and neighbors > 3:
        return "overpopulation"

    return "remain_dead"


def embed_neighborhood(grid, size=9):
    """
    Put a 3x3 neighborhood in the center of a larger empty board.

    The larger board avoids making the model operate on an unnaturally
    tiny spatial input while preserving the local center neighborhood.
    """
    board = torch.zeros(1, 1, size, size)

    c = size // 2

    board[0, 0, c - 1:c + 2, c - 1:c + 2] = grid

    return board


@torch.no_grad()
def test_model(model, patterns):
    model.eval()

    total = 0
    correct = 0

    rule_stats = {
        "birth": [0, 0],
        "survival": [0, 0],
        "underpopulation": [0, 0],
        "overpopulation": [0, 0],
        "remain_dead": [0, 0],
    }

    failures = []

    for grid in patterns:
        board = embed_neighborhood(grid)

        logits = model(board)

        c = board.shape[-1] // 2

        prediction = int(logits[0, 0, c, c].item() > 0)

        target = true_center_state(grid)

        rule = classify_rule(grid)

        total += 1
        rule_stats[rule][1] += 1

        if prediction == target:
            correct += 1
            rule_stats[rule][0] += 1
        else:
            failures.append({
                "grid": grid.clone(),
                "rule": rule,
                "target": target,
                "prediction": prediction,
            })

    return correct, total, rule_stats, failures


def load_convnet(checkpoint_path, width):
    """
    Recreate LifeConvNet and load its state_dict.
    """

    # Your sweep checkpoints use the standard architecture.
    model = LifeConvNet(width=width)

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)

    return model


def discover_sweep_models():
    sweep_dir = Path("runs/sweep")

    models = []

    if not sweep_dir.exists():
        raise FileNotFoundError(
            "Could not find runs/sweep. Run this script from the repository root."
        )

    for directory in sweep_dir.iterdir():
        if not directory.is_dir():
            continue

        match = re.fullmatch(r"w(\d+)_s(\d+)", directory.name)

        if not match:
            continue

        width = int(match.group(1))
        seed = int(match.group(2))

        checkpoint = directory / "model.pt"

        if checkpoint.exists():
            models.append((width, seed, checkpoint))

    return sorted(models)


def print_rule_stats(stats):
    labels = [
        ("birth", "Birth"),
        ("survival", "Survival"),
        ("underpopulation", "Underpopulation"),
        ("overpopulation", "Overpopulation"),
        ("remain_dead", "Remain dead"),
    ]

    for key, label in labels:
        correct, total = stats[key]

        accuracy = 100.0 * correct / total if total else 0.0

        print(
            f"    {label:<18} "
            f"{correct:>3}/{total:<3} "
            f"{accuracy:>7.2f}%"
        )


def main():
    patterns = make_all_neighborhoods()

    print("=" * 78)
    print("CONWAY'S GAME OF LIFE - EXHAUSTIVE NEURAL RULE RECOVERY")
    print("=" * 78)

    print(f"\nTesting all {len(patterns)} possible 3x3 neighborhoods.")

    checkpoints = discover_sweep_models()

    print(f"Found {len(checkpoints)} ConvNet checkpoints.\n")

    results = []

    for width, seed, checkpoint in checkpoints:

        try:
            model = load_convnet(checkpoint, width)

        except Exception as exc:
            print(
                f"SKIP  width={width:<3} seed={seed:<2} "
                f"{checkpoint}: {exc}"
            )
            continue

        correct, total, stats, failures = test_model(
            model,
            patterns,
        )

        accuracy = 100.0 * correct / total

        results.append({
            "width": width,
            "seed": seed,
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "failures": failures,
        })

        exact = "YES" if correct == total else "NO"

        print(
            f"width={width:<3} "
            f"seed={seed:<2} "
            f"{correct:>3}/{total} "
            f"{accuracy:>7.2f}% "
            f"exact={exact}"
        )

        print_rule_stats(stats)

        print()

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)

    widths = sorted(set(r["width"] for r in results))

    for width in widths:

        subset = [
            r for r in results
            if r["width"] == width
        ]

        mean_accuracy = sum(
            r["accuracy"] for r in subset
        ) / len(subset)

        exact_runs = sum(
            r["correct"] == 512
            for r in subset
        )

        print(
            f"width={width:<3} "
            f"mean rule accuracy={mean_accuracy:>7.2f}%   "
            f"exact recovery={exact_runs}/{len(subset)}"
        )

    print("\n" + "=" * 78)
    print("EXAMPLE FAILURES")
    print("=" * 78)

    failing_runs = [
        r for r in results
        if r["failures"]
    ]

    if not failing_runs:
        print("\nEvery tested model recovered all 512 rules exactly.")

    else:
        # Show failures for the best non-perfect run.
        run = max(
            failing_runs,
            key=lambda r: r["accuracy"],
        )

        print(
            f"\nShowing failures for width={run['width']} "
            f"seed={run['seed']} "
            f"({run['correct']}/512 correct)\n"
        )

        for i, failure in enumerate(run["failures"][:10], start=1):

            grid = failure["grid"].int()

            print(
                f"Failure {i}: "
                f"{failure['rule']} | "
                f"true={failure['target']} | "
                f"predicted={failure['prediction']}"
            )

            for row in grid:
                print(
                    " ".join(
                        "1" if x.item() else "0"
                        for x in row
                    )
                )

            print()


if __name__ == "__main__":
    main()