import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ============================================================
# Experimental results
# Exhaustive evaluation over all 512 possible 3x3
# Conway's Game of Life neighborhoods.
# ============================================================

results = {
    1: [72.66, 73.24, 76.37],
    2: [69.34, 87.30, 73.05],
    3: [
        100.00,
        76.37,
        72.66,
        79.10,
        100.00,
        82.23,
        100.00,
        100.00,
        100.00,
        100.00,
    ],
    4: [
        100.00,
        89.06,
        100.00,
        100.00,
        100.00,
        100.00,
        98.24,
        100.00,
        76.37,
        100.00,
    ],
    8: [
        100.00,
        100.00,
        100.00,
    ],
    16: [
        100.00,
        100.00,
        100.00,
    ],
    32: [
        100.00,
        100.00,
        100.00,
    ],
    64: [
        100.00,
        100.00,
        100.00,
    ],
}


# ============================================================
# Compute summary statistics
# ============================================================

widths = list(results.keys())

means = np.array(
    [np.mean(results[w]) for w in widths]
)

exact_counts = np.array(
    [
        sum(np.isclose(v, 100.0) for v in results[w])
        for w in widths
    ]
)

total_counts = np.array(
    [len(results[w]) for w in widths]
)

x = np.arange(len(widths))


# ============================================================
# Create output directory
# ============================================================

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "rule_recovery_vs_width.png"


# ============================================================
# Create figure
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))


# ------------------------------------------------------------
# Individual seed results
# ------------------------------------------------------------

for i, width in enumerate(widths):

    values = np.asarray(results[width])

    # Deterministic jitter so overlapping runs remain visible.
    offsets = np.linspace(
        -0.16,
        0.16,
        len(values),
    )

    ax.scatter(
        np.full(len(values), i) + offsets,
        values,
        s=70,
        alpha=0.55,
        edgecolors="none",
        zorder=3,
        label="Individual training seed"
        if i == 0
        else None,
    )


# ------------------------------------------------------------
# Mean accuracy
# ------------------------------------------------------------

ax.plot(
    x,
    means,
    marker="o",
    markersize=8,
    linewidth=2.4,
    zorder=4,
    label="Mean rule accuracy",
)


# ------------------------------------------------------------
# 100% exact-recovery reference line
# ------------------------------------------------------------

ax.axhline(
    y=100,
    linestyle="--",
    linewidth=1.4,
    alpha=0.65,
    zorder=1,
)

ax.text(
    -0.42,
    100.65,
    "Exact rule recovery: 512 / 512",
    fontsize=10,
    fontweight="bold",
    ha="left",
)


# ------------------------------------------------------------
# Exact-recovery counts
# ------------------------------------------------------------

for i in range(len(widths)):

    ax.text(
        i,
        102.0,
        f"{exact_counts[i]}/{total_counts[i]} exact",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )


# ------------------------------------------------------------
# Separate the three experimentally observed regimes
# ------------------------------------------------------------

ax.axvline(
    1.5,
    linestyle=":",
    linewidth=1.2,
    alpha=0.35,
)

ax.axvline(
    3.5,
    linestyle=":",
    linewidth=1.2,
    alpha=0.35,
)


# ------------------------------------------------------------
# Regime annotations
# ------------------------------------------------------------

ax.text(
    0.5,
    66.2,
    "Under-capacity",
    ha="center",
    va="center",
    fontsize=10,
    fontstyle="italic",
)

ax.text(
    2.5,
    66.2,
    "Seed-sensitive transition",
    ha="center",
    va="center",
    fontsize=10,
    fontstyle="italic",
)

ax.text(
    5.5,
    66.2,
    "Reliable exact recovery",
    ha="center",
    va="center",
    fontsize=10,
    fontstyle="italic",
)


# ============================================================
# Axis formatting
# ============================================================

ax.set_xticks(x)
ax.set_xticklabels(
    [str(w) for w in widths],
    fontsize=11,
)

ax.set_xlabel(
    "ConvNet Width",
    fontsize=12,
)

ax.set_ylabel(
    "Exact Local Rule Accuracy (%)",
    fontsize=12,
)

ax.set_title(
    "ConvNet Capacity Controls Reliable Recovery\n"
    "of Conway's Game of Life Rule",
    fontsize=16,
    pad=16,
)

ax.set_xlim(
    -0.5,
    len(widths) - 0.5,
)

ax.set_ylim(
    65,
    104,
)

ax.grid(
    axis="y",
    alpha=0.22,
)

ax.tick_params(
    axis="y",
    labelsize=11,
)


# ============================================================
# Legend
# ============================================================

ax.legend(
    loc="lower right",
    fontsize=10,
    frameon=True,
)


# ============================================================
# Final layout and save
# ============================================================

fig.tight_layout()

fig.savefig(
    output_file,
    dpi=250,
    bbox_inches="tight",
)

plt.close(fig)

print(f"saved {output_file}")