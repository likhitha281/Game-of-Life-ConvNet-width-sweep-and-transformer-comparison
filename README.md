# Can a neural network learn the laws of a universe?

APM 527 (Deep Neural Networks) project: learning Conway's Game of Life from examples.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python train.py --width 8 --steps 5000      # single run, prints progress
python sweep.py                             # width x seed sweep -> runs/sweep/
python plot_sweep.py                        # -> figures/width_sweep.png
```

## Layout
- `life/data.py`   exact Life rule (torus), random board generator
- `life/models.py` ConvNet: 3x3 conv -> 1x1 convs, `width` channels
- `train.py`       training + evaluation (per-cell and whole-board accuracy, generalization grid, rollouts)
- `sweep.py`       resumable width x seed sweep
- `plot_sweep.py`  sweep figure

## Metrics
- per-cell accuracy: fraction of cells predicted correctly
- whole-board accuracy: board counts only if every cell is right (the strict one we report)
- generalization grid: board sizes 32/64/128 x densities 0.1/0.3/0.5/0.7
- rollout: 10 steps feeding the model its own predictions

## Live simulator (GitHub Pages)
`docs/` is a static site: the true Game of Life next to the trained ConvNets and transformer, all running in the browser
(`docs/engine.js` re-implements the models in JavaScript; `docs/models.js` holds the exported weights).

```bash
python export_weights.py        # regenerates docs/models.js from runs/ (needs the trained models)
```
To preview locally, open `docs/index.html` in a browser. To publish: GitHub repo -> Settings -> Pages -> Deploy from a branch -> `main` / `/docs`.
