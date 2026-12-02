"""Export trained models to docs/models.js for the static GitHub Pages simulator.

python export_weights.py
python export_weights.py --model conv=runs/sweep/w8_s0 --model stuck=runs/sweep/w4_s8 --model transformer=runs/transformer/sin_s0
Weights are stored as base64 float32 (exact), so the browser reproduces PyTorch's outputs.
"""
import argparse
import base64
import json
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--model", action="append", default=None, help="NAME=RUN_DIR (repeatable)")
p.add_argument("--size", type=int, default=16, help="board size of the simulator")
p.add_argument("--out", default="docs/models.js")
a = p.parse_args()


def b64(t):
    return base64.b64encode(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()).decode()


def export_conv(sd):
    idx = sorted({int(k.split(".")[1]) for k in sd})
    layers = []
    for n, i in enumerate(idx):
        w, b = sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]
        layers.append(dict(kind="conv3" if w.shape[-1] == 3 else "conv1", out=w.shape[0], inp=w.shape[1],
                           relu=n < len(idx) - 1, w=b64(w), b=b64(b)))
    return dict(type="conv", layers=layers)


def export_tf(sd, r):
    names = dict(in_w="self_attn.in_proj_weight", in_b="self_attn.in_proj_bias",
                 out_w="self_attn.out_proj.weight", out_b="self_attn.out_proj.bias",
                 l1_w="linear1.weight", l1_b="linear1.bias", l2_w="linear2.weight", l2_b="linear2.bias",
                 n1_w="norm1.weight", n1_b="norm1.bias", n2_w="norm2.weight", n2_b="norm2.bias")
    return dict(type="transformer", d=r["d_model"], heads=r["heads"], pos=r["pos"],
                ff=sd["enc.layers.0.linear1.weight"].shape[0],
                embed_w=b64(sd["embed.weight"]), embed_b=b64(sd["embed.bias"]),
                out_w=b64(sd["out.weight"]), out_b=b64(sd["out.bias"]),
                layers=[{k: b64(sd[f"enc.layers.{i}.{v}"]) for k, v in names.items()} for i in range(r["layers"])])


defaults = ["conv=runs/sweep/w8_s0", "stuck=runs/sweep/w4_s8", "transformer=runs/transformer/sin_s0"]
specs = a.model or [s for s in defaults if Path(s.split("=", 1)[1]).exists()]
if not specs:
    raise SystemExit("No models found. Pass --model NAME=RUN_DIR.")
models = []
for spec in specs:
    name, path = spec.split("=", 1)
    d = Path(path)
    r = json.loads((d / "result.json").read_text())
    sd = torch.load(d / "model.pt", map_location="cpu")
    if r.get("model") == "transformer":
        info = f"transformer ({r['pos']} positions, {r['params']:,} params)"
        models.append(dict(name=name, info=info, spec=export_tf(sd, r)))
    else:
        info = f"ConvNet (width {r['width']}, {r['params']:,} params)"
        models.append(dict(name=name, info=info, spec=export_conv(sd)))
    print("exported", name, "-", info)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("window.LIFE_MODELS = " + json.dumps(dict(size=a.size, models=models)) + ";\n")
print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")
