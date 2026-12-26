"""Baseline: an EXTERNAL gate. A MobileNetV3-Small window classifier
(the same 1-channel, 256 px setup as the image baseline of LightYolo-SSO) decides
fault / no fault; windows it calls faulty go to the full WSN-YOLO.
This is the main alternative to an exit inside the detector.

Run from the LightYolo-SSO root (GPU):
  python Adaptive-LightYolo-SSO/src/external_cascade.py --data rebuild-v2/configs/loc_hard_dicc.yaml --seeds 3 \
     --out gate_cache/cascade_loc_hard
Writes scores.npz (val/test p_fault per window id and seed), meta.json (params, GFLOPs),
and mobilenetv3s_gate.onnx (seed 0) for the Raspberry Pi.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import split_image_paths, read_labels, window_id, auroc


def build():
    from torchvision import models as tvm
    m = tvm.mobilenet_v3_small(num_classes=2)
    m.features[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)
    return m


class Set(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.y = [int(len(read_labels(p)) > 0) for p in paths]
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        from PIL import Image
        x = np.array(Image.open(self.paths[i]).convert("L"), dtype=np.float32)[None] / 255.0
        return torch.tensor(x), self.y[i]


def scores(net, ds, dev, bs=128):
    net.eval(); out = []
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=4)
    with torch.no_grad():
        for xb, _ in dl:
            out.append(torch.softmax(net(xb.to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def export_onnx(net, side, out):
    net.eval().cpu(); x = torch.zeros(1, 1, side, side); f = os.path.join(out, "mobilenetv3s_gate.onnx")
    try:
        torch.onnx.export(net, x, f, opset_version=12, input_names=["image"], output_names=["logits"], dynamo=False)
    except TypeError:
        torch.onnx.export(net, x, f, opset_version=12, input_names=["image"], output_names=["logits"])
    print("wrote", f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-only", action="store_true", help="only write mobilenetv3s_gate.onnx from mobilenetv3s_s0.pt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.export_only:
        net = build(); net.load_state_dict(torch.load(os.path.join(a.out, "mobilenetv3s_s0.pt"), map_location="cpu"))
        side = json.load(open(os.path.join(a.out, "meta.json"))).get("input", 256) if os.path.exists(os.path.join(a.out, "meta.json")) else 256
        export_onnx(net, side, a.out); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {s: Set(split_image_paths(a.data, s)) for s in ("train", "val", "test")}
    side = np.array(__import__("PIL.Image", fromlist=["Image"]).open(sets["train"].paths[0])).shape[0]
    save = {}
    for s in range(a.seeds):
        torch.manual_seed(s); np.random.seed(s)
        net = build().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        lossf = nn.CrossEntropyLoss()
        dl = torch.utils.data.DataLoader(sets["train"], batch_size=a.batch, shuffle=True, num_workers=4)
        t0 = time.time()
        for _ in range(a.epochs):
            net.train()
            for xb, yb in dl:
                opt.zero_grad(); lossf(net(xb.to(dev)), yb.to(dev)).backward(); opt.step()
        for sp in ("val", "test"):
            p = scores(net, sets[sp], dev)
            save[f"{sp}_ids_s{s}"] = np.array([window_id(q) for q in sets[sp].paths])
            save[f"{sp}_p_s{s}"] = p
        print(f"seed {s}: test AUROC {auroc(sets['test'].y, save[f'test_p_s{s}']):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if s == 0:
            torch.save(net.state_dict(), os.path.join(a.out, "mobilenetv3s_s0.pt"))
            try:
                export_onnx(net, side, a.out)
            except Exception as e:   # some GPU nodes lack the libraries ONNX needs; export later on the login node
                print("ONNX export skipped here (run again with --export-only on the login node):", e)
            net.to(dev)
    np.savez(os.path.join(a.out, "scores.npz"), **save)
    from thop import profile
    net = build().eval()
    macs, params = profile(net, inputs=(torch.zeros(1, 1, side, side),), verbose=False)
    meta = dict(model="mobilenet_v3_small, 1-channel input", input=side, seeds=a.seeds, epochs=a.epochs,
                params=int(sum(p.numel() for p in net.parameters())), gflops=2 * macs / 1e9)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
