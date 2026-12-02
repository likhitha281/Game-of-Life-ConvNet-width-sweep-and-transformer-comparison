import itertools
from pathlib import Path

import torch

from life.models import LifeConvNet
from life.transformer import LifeTransformer


# ------------------------------------------------------------
# Ground-truth Game of Life rule
# ------------------------------------------------------------

def make_all_neighborhoods():
    """All 2^9 = 512 possible binary 3x3 neighborhoods."""
    patterns = []

    for bits in itertools.product([0.0, 1.0], repeat=9):
        grid = torch.tensor(
            bits,
            dtype=torch.float32,
        ).reshape(3, 3)

        patterns.append(grid)

    return torch.stack(patterns)


def true_center_state(grid):
    center = int(grid[1, 1].item())
    neighbors = int(grid.sum().item()) - center

    if center == 0 and neighbors == 3:
        return 1

    if center == 1 and neighbors in (2, 3):
        return 1

    return 0


def classify_rule(grid):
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


# ------------------------------------------------------------
# Board construction
# ------------------------------------------------------------

def embed_neighborhood(grid, size, center_y, center_x):
    """
    Embed one 3x3 neighborhood into an otherwise-dead board.

    center_y, center_x specify where the CENTER CELL of
    the 3x3 pattern is placed.
    """
    board = torch.zeros(
        1,
        1,
        size,
        size,
        dtype=torch.float32,
    )

    board[
        0,
        0,
        center_y - 1:center_y + 2,
        center_x - 1:center_x + 2,
    ] = grid

    return board


# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------

def load_transformer(pos):
    checkpoint = Path(
        f"runs/transformer/{pos}_s0/model.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    model = LifeTransformer(
        d_model=64,
        heads=4,
        layers=3,
        ff=256,
        pos=pos,
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


def load_convnet():
    checkpoint = Path(
        "runs/sweep/w8_s0/model.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    model = LifeConvNet(width=8)

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

@torch.no_grad()
def evaluate_position(
    model,
    patterns,
    size,
    center_y,
    center_x,
):
    correct = 0

    rule_stats = {
        "birth": [0, 0],
        "survival": [0, 0],
        "underpopulation": [0, 0],
        "overpopulation": [0, 0],
        "remain_dead": [0, 0],
    }

    predictions = []

    for grid in patterns:

        board = embed_neighborhood(
            grid,
            size,
            center_y,
            center_x,
        )

        logits = model(board)

        pred = int(
            logits[
                0,
                0,
                center_y,
                center_x,
            ].item() > 0
        )

        target = true_center_state(grid)
        rule = classify_rule(grid)

        predictions.append(pred)

        rule_stats[rule][1] += 1

        if pred == target:
            correct += 1
            rule_stats[rule][0] += 1

    return correct, rule_stats, predictions


def print_rule_stats(stats):
    labels = [
        ("birth", "Birth"),
        ("survival", "Survival"),
        ("underpopulation", "Underpopulation"),
        ("overpopulation", "Overpopulation"),
        ("remain_dead", "Remain dead"),
    ]

    for key, label in labels:
        good, total = stats[key]

        accuracy = (
            100.0 * good / total
            if total
            else 0.0
        )

        print(
            f"      {label:<18}"
            f"{good:>3}/{total:<3}"
            f"{accuracy:>8.2f}%"
        )


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

def main():

    torch.set_num_threads(1)

    patterns = make_all_neighborhoods()

    board_size = 16

    # All positions are safely away from the boundary.
    positions = {
        "center": (8, 8),
        "upper-left": (3, 3),
        "upper-right": (3, 12),
        "lower-left": (12, 3),
        "lower-right": (12, 12),
    }

    print("=" * 78)
    print(
        "CONVNET VS TRANSFORMER - "
        "SPATIAL RULE RECOVERY"
    )
    print("=" * 78)

    print(
        f"\nBoard size: {board_size}x{board_size}"
    )

    print(
        f"Local configurations: {len(patterns)}"
    )

    print(
        f"Spatial positions: {len(positions)}"
    )

    models = {
        "ConvNet w=8": load_convnet(),
        "Transformer sin": load_transformer("sin"),
        "Transformer none": load_transformer("none"),
    }

    all_results = {}

    for model_name, model in models.items():

        print("\n" + "=" * 78)
        print(model_name)
        print("=" * 78)

        model_results = {}

        reference_predictions = None

        for position_name, (y, x) in positions.items():

            correct, stats, predictions = evaluate_position(
                model,
                patterns,
                board_size,
                y,
                x,
            )

            accuracy = 100.0 * correct / 512

            model_results[position_name] = {
                "correct": correct,
                "accuracy": accuracy,
                "predictions": predictions,
            }

            print(
                f"\n  Position: {position_name:<12}"
                f" ({y:>2},{x:>2})"
            )

            print(
                f"  Exact local rule recovery: "
                f"{correct}/512 "
                f"({accuracy:.2f}%)"
            )

            print_rule_stats(stats)

            if reference_predictions is None:
                reference_predictions = predictions

            else:
                changed = sum(
                    a != b
                    for a, b in zip(
                        reference_predictions,
                        predictions,
                    )
                )

                print(
                    f"      Predictions changed vs center: "
                    f"{changed}/512"
                )

        all_results[model_name] = model_results

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)

    print(
        "\nModel                     "
        "Center     UL        UR        LL        LR"
    )

    print("-" * 78)

    for model_name, results in all_results.items():

        values = []

        for position in positions:
            values.append(
                results[position]["accuracy"]
            )

        print(
            f"{model_name:<25}"
            + "".join(
                f"{value:>9.2f}%"
                for value in values
            )
        )

    # --------------------------------------------------------
    # Translation consistency
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("TRANSLATION CONSISTENCY")
    print("=" * 78)

    print(
        "\nFor each of the 512 neighborhoods, this asks whether "
        "the model made the SAME prediction at all five positions."
    )

    for model_name, results in all_results.items():

        prediction_lists = [
            results[position]["predictions"]
            for position in positions
        ]

        consistent = 0

        for i in range(512):

            values = {
                predictions[i]
                for predictions in prediction_lists
            }

            if len(values) == 1:
                consistent += 1

        percentage = 100.0 * consistent / 512

        print(
            f"{model_name:<25}"
            f"{consistent:>3}/512 "
            f"({percentage:>6.2f}%)"
        )


if __name__ == "__main__":
    main()