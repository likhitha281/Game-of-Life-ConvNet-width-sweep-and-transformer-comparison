# Can a neural network learn the laws of a universe?

**Learning Conway's Game of Life with ConvNets and Transformers** · APM 527 Deep Neural Networks, Arizona State University · Likhitha Sindhu Geddam

Game of Life has a tiny, exactly known rule, so we can test *precisely* what a network has learned instead of settling for "high accuracy".
This project asks: **which architectures learn the rule, how reliably, and does it carry over to new board sizes, densities and positions?**

**[Live demo](https://likhitha281.github.io/Game-of-Life-ConvNet-width-sweep-and-transformer-comparison/)**: the true rule running next to the trained models, in your browser.

![Rollout: true rule vs a solved network vs a stuck network](figures/demo_rollout.gif)

## The rule
Each cell's next state depends only on its 3×3 neighborhood (on a torus):
a dead cell with exactly 3 live neighbors is born; a live cell with 2 or 3 live neighbors survives; every other cell is dead next step.
Training boards are generated fresh at every step, so there is no fixed dataset to memorize.

## Key results

| Finding | Evidence |
|---|---|
| **Capacity decides reliability.** A ConvNet with 8+ channels (161 parameters) learns the exact rule in every seed. | Width ≥ 8: 512/512 neighborhoods correct for every seed. Width 1–2: 0/3 seeds exact. Width 3: 6/10. Width 4: 7/10. |
| **Exact models generalize.** | 100% on 128×128 boards and density 0.7. |
| **Same network, different seed: solved or stuck.** | Width 3, 10 seeds: solved runs sit on a loss plateau, then jump to 100%; stuck runs stay at about 63% per-cell accuracy. Some failures are slow, not stuck (width 4 seed 6 needed about 7,000 steps; seed 8 stayed stuck for 20,000). |
| **A global-attention transformer is a poor fit.** About 150k parameters, yet unstable across seeds and 0% at 32×32. | 3 seeds with positions: 78.5%, 0% and 26.2% whole-board at 16×16. |
| **Limiting attention to the 3×3 neighborhood fixes it**, with no positional encodings. | 3 of 3 seeds exact at 16×16, 32×32 and density 0.7. |
| **Tight locality, not positions, is what carries over.** | With sinusoidal positions, the 3×3 mask is exact at 16×16 but 0% at 32×32. |

### ConvNet width sweep
![Exact rule recovery versus width](figures/rule_recovery_vs_width.png)

### Solved vs stuck seeds, and what the network learned
![Width 3 training curves](figures/curves_w3.png)
![Learned 3x3 filters](figures/filters.png)

The width-8 filters put near-equal weight on the 8 neighbors and a different weight on the center, similar to a neighbor count. We describe the pattern but do not claim more than that.

### Position tests
The same 3×3 pattern is placed at five positions on a 16×16 board.
The ConvNet gets 512/512 at all five (it is translation-equivariant by construction). The transformer with positions scores 100% at the center and 96.3–98.8% elsewhere. Without positions it scores 72.66% everywhere, the same as always predicting "dead".

![Spatial generalization](figures/spatial_rule_generalization.png)

### Transformer variants and the attention-radius sweep
Whole-board accuracy at density 0.3 (mean over seeds):

| Variant | Seeds | 16×16 | 32×32 |
|---|---|---|---|
| Local 3×3, no positions | 3 | **1.00** | **1.00** |
| Local 3×3, sinusoidal positions | 1 | 1.00 | 0.00 |
| Local radius 2 / 3, no positions | 1 each | 0.00 | 0.00 |
| Local radius 2 / 3, sinusoidal positions | 1 each | 0.72 / 0.57 | 0.00 |
| Global, sinusoidal positions | 3 | 0.35 (range 0.00–0.79) | 0.00 |
| Global, no positions | 1 | 0.00 | 0.00 |

![Transformer seeds](figures/transformer_seeds.png)
![Attention radius sweep](figures/radius_sweep.png)

### Limitations (read these before citing a number)
- **Unequal training budgets.** ConvNets: 5,000 steps. Global-attention transformers: 1,500 steps. Local-attention transformers: 500 steps (one 3×3 seed: 1,500).
- **Radius 2–3 without positions had not left the loss plateau after 500 steps.** They may be slower rather than impossible. Radius 0 (the cell alone) is a control: it cannot see neighbors.
- **The radius sweep and the global-no-positions run have one seed each.**
- The 3×3 mask hands the transformer the ConvNet's key inductive bias, so its success confirms the role of locality rather than surprising us.

## Quick start

```bash
git clone https://github.com/likhitha281/Game-of-Life-ConvNet-width-sweep-and-transformer-comparison.git
cd Game-of-Life-ConvNet-width-sweep-and-transformer-comparison
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py --width 8 --steps 5000                  # trains one ConvNet, prints progress
```
Requires Python 3.10+ and PyTorch ≥ 2.0. A GPU is not required; the ConvNets are tiny. Transformer runs take a few minutes per 500 steps on CPU.

## Reproduce the experiments

**ConvNet width sweep**
```bash
python sweep.py --widths 1 2 3 4 8 16 32 64 --seeds 0 1 2 --steps 5000   # resumable; writes runs/sweep/
python plot_sweep.py                                                      # figures/width_sweep.png
python curves.py --width 3                                                # solved vs stuck training curves
python analyze.py --filter_width 8                                        # summary table, rollout drift, learned filters
python rule_test.py                                                       # exhaustive 512-neighborhood test
```

**Transformers**
```bash
python train_transformer.py --pos sin --steps 1500                        # global attention + positions
python train_transformer.py --local --pos none --steps 500 --seed 1       # 3x3 attention mask, no positions
python train_transformer.py --radius 2 --pos none --steps 500             # attention radius sweep (1 = 3x3)
python summarize_transformers.py                                          # transformer_seeds.png + radius_sweep.png
python compare.py runs/conv16_w8/result.json runs/transformer/sin_s0/result.json
```

**Demo figures**
```bash
python demo.py --gif                                                      # true rule vs solved vs stuck ConvNet
```

## Metrics
- **Per-cell accuracy:** fraction of cells predicted correctly.
- **Whole-board accuracy:** a board counts only if every cell is right. This is the strict metric we report.
- **512 test:** each possible 3×3 pattern is placed on an empty 9×9 board and the center cell is read.
- **Generalization grid:** board sizes 32/64/128 × densities 0.1/0.3/0.5/0.7.
- **Rollout:** 10 steps, feeding the model its own predictions.

## Repository layout
| Path | Purpose |
|---|---|
| `life/data.py` | Exact Life rule (torus) and random board generator |
| `life/models.py` | ConvNet: 3×3 conv → 1×1 convs, `width` channels |
| `life/transformer.py` | Cell-token transformer (3 layers, 4 heads, optional local mask and positions) |
| `train.py`, `train_transformer.py` | Training and evaluation |
| `sweep.py`, `plot_sweep.py` | Width × seed sweep and its figure |
| `curves.py`, `analyze.py`, `compare.py` | Training curves, filter analysis, ConvNet-vs-transformer comparison |
| `rule_test.py`, `transformer_rule_test.py` | Exhaustive rule-recovery and position tests |
| `summarize_transformers.py` | Seed summary table and radius-sweep figure |
| `demo.py` | Demo visuals |
| `export_weights.py` | Exports trained models into `docs/models.js` for the live demo |
| `docs/` | Static GitHub Pages site (`engine.js` re-implements the models in JavaScript) |
| `figures/` | All figures used above |

## Live demo (GitHub Pages)
`docs/` is a static site that runs the true Game of Life next to the trained ConvNets and a transformer. Everything runs client-side; weights are stored as base64 float32 so the browser matches PyTorch.

```bash
python export_weights.py        # regenerates docs/models.js from runs/ (needs the trained models)
```
To preview locally, open `docs/index.html`. To publish: repository **Settings → Pages → Deploy from a branch → `main` / `/docs`**.
The demo currently includes the width-8 ConvNet, a stuck width-4 ConvNet and the global-attention transformer with positions.

## Course
APM 527 Deep Neural Networks, Arizona State University, December 2026.
