import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ============================================================
# Experimental results
#
# Each model was evaluated on all 512 possible 3x3 Game of
# Life neighborhoods embedded at five locations on a 16x16
# board.
# ============================================================

positions = [
    "Center",
    "Upper-left",
    "Upper-right",
    "Lower-left",
    "Lower-right",
]

convnet = [
    100.00,
    100.00,
    100.00,
    100.00,
    100.00,
]

transformer_sin = [
    100.00,
    96.29,
    98.83,
    98.44,
    96.29,
]

transformer_none = [
    72.66,
    72.66,
    72.66,
    72.66,
    72.66,
]


# Translation consistency from the same experiment.
translation_consistency = {
    "ConvNet w=8": 100.00,
    "Transformer + PE": 93.16,
    "Transformer - PE": 100.00,
}


# ============================================================
# Output directory
# ============================================================

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIGURE 2A
# Spatial rule recovery
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6.5))

x = np.arange(len(positions))


ax.plot(
    x,
    convnet,
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="ConvNet w=8",
)

ax.plot(
    x,
    transformer_sin,
    marker="s",
    markersize=8,
    linewidth=2.5,
    label="Transformer + positional encoding",
)

ax.plot(
    x,
    transformer_none,
    marker="^",
    markersize=8,
    linewidth=2.5,
    label="Transformer - positional encoding",
)


# Exact recovery reference
ax.axhline(
    100,
    linestyle="--",
    linewidth=1.2,
    alpha=0.5,
)

ax.text(
    0.03,
    100.7,
    "Exact recovery = 512 / 512 rules",
    fontsize=10,
    fontweight="bold",
)


# Annotate Transformer + PE results
for i, value in enumerate(transformer_sin):

    if i == 0:
        continue

    ax.annotate(
        f"{value:.2f}%",
        xy=(i, value),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )


# Annotate no-position result once
ax.annotate(
    "72.66% at every position",
    xy=(2, 72.66),
    xytext=(0, 15),
    textcoords="offset points",
    ha="center",
    fontsize=10,
    fontweight="bold",
)


ax.set_xticks(x)
ax.set_xticklabels(
    positions,
    fontsize=10,
)

ax.set_ylabel(
    "Exact Local Rule Accuracy (%)",
    fontsize=12,
)

ax.set_xlabel(
    "Location of the Same 3x3 Neighborhood",
    fontsize=12,
)

ax.set_title(
    "Architectural Inductive Bias Controls Spatial Rule Generalization",
    fontsize=15,
    pad=16,
)

ax.set_ylim(
    68,
    104,
)

ax.grid(
    axis="y",
    alpha=0.22,
)

ax.legend(
    loc="lower left",
    fontsize=10,
    frameon=True,
)

fig.tight_layout()

figure_a = (
    output_dir /
    "spatial_rule_generalization.png"
)

fig.savefig(
    figure_a,
    dpi=250,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FIGURE 2B
# Translation consistency
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

model_names = list(
    translation_consistency.keys()
)

consistency_values = list(
    translation_consistency.values()
)

x2 = np.arange(len(model_names))


bars = ax.bar(
    x2,
    consistency_values,
    width=0.58,
)


# Value labels
for bar, value in zip(
    bars,
    consistency_values,
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.6,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )


ax.axhline(
    100,
    linestyle="--",
    linewidth=1.2,
    alpha=0.5,
)


ax.set_xticks(x2)

ax.set_xticklabels(
    model_names,
    fontsize=10,
)

ax.set_ylabel(
    "Translation Consistency (%)",
    fontsize=12,
)

ax.set_title(
    "Does the Model Make the Same Prediction\n"
    "When the Same Local Pattern Moves?",
    fontsize=15,
    pad=14,
)

ax.set_ylim(
    88,
    103,
)

ax.grid(
    axis="y",
    alpha=0.22,
)

fig.tight_layout()

figure_b = (
    output_dir /
    "translation_consistency.png"
)

fig.savefig(
    figure_b,
    dpi=250,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Print experiment summary
# ============================================================

print(f"saved {figure_a}")
print(f"saved {figure_b}")

print()
print("=" * 65)
print("SPATIAL GENERALIZATION SUMMARY")
print("=" * 65)

print(
    "ConvNet w=8:"
    "               100% at all five positions"
)

print(
    "Transformer + PE:"
    "          100% center, 96.29-98.83% elsewhere"
)

print(
    "Transformer - PE:"
    "          72.66% at every position"
)

print()

print(
    "Translation consistency:"
)

for model, value in translation_consistency.items():

    print(
        f"  {model:<24} {value:>6.2f}%"
    )

print()

print(
    "Interpretation:"
)

print(
    "- ConvNet recovered the rule exactly and transferred it "
    "across spatial locations."
)

print(
    "- Transformer + PE recovered the center rule exactly but "
    "was not perfectly translation-consistent."
)

print(
    "- Transformer - PE was translation-consistent but failed "
    "to recover birth and survival behavior."
)