"""Paper 3, step 3: export the gated detector for the Raspberry Pi.

Writes, for the chosen exit layer L and gate (from p3_gate.py *_gate.pt):
  full.onnx         image -> raw detections (the unchanged WSN-YOLO, as in Paper 2)
  stageA_gate.onnx  image -> p_fault + the feature maps stage B needs (layers 0..L)
  stageB.onnx       those feature maps -> raw detections (layers L+1..end)
  gate_config.json  threshold, tensor names, exit layer
  pi_windows/       the test windows as PNG + labels.csv (id, faulty) for the stream test
The split is checked numerically: stage A + stage B must reproduce full.onnx.

Run on the DICC LOGIN node (the GPU nodes lack a library ONNX needs), from ~/yolov7_maidul:
  python paper3_kit/p3_export_onnx.py --gate p3_results/loc_hard_gate.pt \
     --data rebuild-v2/configs/loc_hard_dicc.yaml --out p3_pi
"""
from __future__ import annotations
import argparse, json, math, os, shutil, sys
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_common import split_image_paths, read_labels, window_id, load_yolov7


def onnx_export(model, args, path, **kw):
    """torch.onnx.export with the classic TorchScript exporter on every PyTorch version
    (PyTorch 1.11 on DICC has no `dynamo` argument; PyTorch >= 2.9 defaults to dynamo)."""
    try:
        torch.onnx.export(model, args, path, opset_version=12, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, args, path, opset_version=12, **kw)


def abs_from(i, f):
    return i - 1 if f == -1 else (i + f if f < 0 else f)


def sources(m, i):
    fl = m.f if isinstance(m.f, list) else [m.f]
    return [abs_from(i, f) for f in fl]


class Part(nn.Module):
    """Runs layers [start, end] of a yolov7 model. inputs: list of absolute layer ids
    whose tensors are fed in (or 'image'); outputs: absolute layer ids to return."""
    def __init__(self, model, start, end, in_ids, out_ids, detect_out=False):
        super().__init__()
        self.layers = model.model
        self.start, self.end, self.in_ids, self.out_ids, self.detect_out = start, end, in_ids, out_ids, detect_out

    def forward(self, *xs):
        y = {}
        if self.in_ids == ["image"]:
            prev = xs[0]
        else:
            for k, t in zip(self.in_ids, xs):
                y[k] = t
            prev = y[self.start - 1]
        for i in range(self.start, self.end + 1):
            m = self.layers[i]
            if m.f == -1:
                inp = prev
            else:
                src = sources(m, i)
                inp = y[src[0]] if not isinstance(m.f, list) else [y[s] for s in src]
            prev = m(inp)
            y[i] = prev
        if self.detect_out:
            return prev[0] if isinstance(prev, tuple) else prev
        return tuple(y[k] for k in self.out_ids)


def _bounds(n, k):
    return [(math.floor(j * n / k), math.ceil((j + 1) * n / k)) for j in range(k)]


class Gate(nn.Module):
    """Pooling + standardisation + head, numerically identical to p3_extract/p3_gate
    (adaptive pooling bins written out as slices so ONNX can export any size)."""
    def __init__(self, g):
        super().__init__()
        self.pool, self.B = g["pool"], int(g["bands"])
        self.register_buffer("mu", torch.tensor(g["mu"], dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(g["sd"], dtype=torch.float32))
        d = len(g["mu"]); h = int(g["hidden"])
        self.fc1, self.fc2 = nn.Linear(d, h), nn.Linear(h, 1)
        st = g["state"]
        self.fc1.weight.data, self.fc1.bias.data = st["net.0.weight"], st["net.0.bias"]
        self.fc2.weight.data, self.fc2.bias.data = st["net.3.weight"], st["net.3.bias"]

    def forward(self, f):
        N, C, H, W = f.shape
        hb = _bounds(H, self.B)
        bm = torch.stack([f[:, :, a:b, :].mean(dim=(2, 3)) for a, b in hb], 2)            # N,C,B
        bx = torch.stack([f[:, :, a:b, :].flatten(2).max(2)[0] for a, b in hb], 2)   # max(dim) exports on torch 1.11; amax does not
        if self.pool == "gap":
            x = bm.mean(2)
        elif self.pool == "gmp":
            x = bx.max(2)[0]
        elif self.pool == "band_avg":
            x = bm.reshape(N, -1)
        elif self.pool == "band_max":
            x = bx.reshape(N, -1)
        elif self.pool == "band_avgmax":
            x = torch.cat([bm.reshape(N, -1), bx.reshape(N, -1)], 1)
        else:  # band_time
            wb = _bounds(W, 4)
            bt = torch.stack([torch.stack([f[:, :, a:b, c:d].mean(dim=(2, 3)) for c, d in wb], 2) for a, b in hb], 2)
            x = bt.reshape(N, -1)
        x = (x - self.mu) / self.sd
        return torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))[:, 0]


class StageA(nn.Module):
    def __init__(self, part, gate, exit_pos):
        super().__init__()
        self.part, self.gate, self.exit_pos = part, gate, exit_pos
    def forward(self, x):
        outs = self.part(x)
        return (self.gate(outs[self.exit_pos]),) + tuple(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, help="*_gate.pt from p3_gate.py")
    ap.add_argument("--weights", default="", help="defaults to the weights recorded in the gate file")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-windows", action="store_true")
    a = ap.parse_args()
    try:
        g = torch.load(a.gate, map_location="cpu", weights_only=False)
    except TypeError:
        g = torch.load(a.gate, map_location="cpu")
    g["mu"], g["sd"] = np.asarray(g["mu"]).tolist(), np.asarray(g["sd"]).tolist()
    model = load_yolov7(a.weights or g["weights"], "cpu")
    model.model[-1].export = False            # keep the grid, as export.py --grid did in Paper 2
    L, img = int(g["layer"]), int(g["img"]); n = len(model.model)
    x = torch.zeros(1, 3, img, img)
    with torch.no_grad():
        ref = model(x)[0]                     # builds the detection grids before tracing

    need = sorted({s for i in range(L + 1, n) for s in sources(model.model[i], i) if s <= L} | {L})
    A = Part(model, 0, L, ["image"], need)
    B = Part(model, L + 1, n - 1, need, [], detect_out=True)
    gate = Gate(g).eval()
    SA = StageA(A, gate, need.index(L)).eval()
    os.makedirs(a.out, exist_ok=True)
    names = [f"f{k}" for k in need]
    with torch.no_grad():
        outsA = SA(x); outB = B(*outsA[1:])
    print("stage A+B vs full max abs diff (torch):", float((outB - ref).abs().max()))
    onnx_export(model, x, os.path.join(a.out, "full.onnx"), input_names=["images"], output_names=["output"])
    onnx_export(SA, x, os.path.join(a.out, "stageA_gate.onnx"), input_names=["images"], output_names=["p_fault"] + names)
    onnx_export(B, tuple(outsA[1:]), os.path.join(a.out, "stageB.onnx"), input_names=names, output_names=["output"])
    cfg = dict(exit_layer=L, pool=g["pool"], bands=g["bands"], threshold=float(g["threshold"]), img=img,
               stageB_inputs=names, weights=a.weights or g["weights"])
    json.dump(cfg, open(os.path.join(a.out, "gate_config.json"), "w"), indent=1)

    try:   # numerical check with onnxruntime, if installed here
        import onnxruntime as ort
        xr = np.random.RandomState(0).rand(1, 3, img, img).astype(np.float32)
        sf = ort.InferenceSession(os.path.join(a.out, "full.onnx"), providers=["CPUExecutionProvider"])
        sa = ort.InferenceSession(os.path.join(a.out, "stageA_gate.onnx"), providers=["CPUExecutionProvider"])
        sb = ort.InferenceSession(os.path.join(a.out, "stageB.onnx"), providers=["CPUExecutionProvider"])
        full = sf.run(None, {"images": xr})[0]
        oa = sa.run(None, {"images": xr})
        ob = sb.run(None, dict(zip(names, oa[1:])))[0]
        with torch.no_grad():
            pt = SA(torch.from_numpy(xr))[0].item()
        print(f"onnx: stage A+B vs full max abs diff {np.abs(ob - full).max():.2e}; p_fault onnx {oa[0][0]:.6f} torch {pt:.6f}")
    except ImportError:
        print("onnxruntime not installed here; the Pi script repeats the check")

    if not a.no_windows:
        wd = os.path.join(a.out, "pi_windows"); os.makedirs(wd, exist_ok=True)
        with open(os.path.join(a.out, "pi_windows", "labels.csv"), "w") as f:
            f.write("id,faulty\n")
            for p in split_image_paths(a.data, "test"):
                shutil.copy(p, os.path.join(wd, os.path.basename(p)))
                f.write(f"{window_id(p)},{int(len(read_labels(p)) > 0)}\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()
