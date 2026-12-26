"""One pass of the FROZEN WSN-YOLO over a benchmark.

For every window image it stores
  * pooled feature descriptors at the candidate exit layers (band means, band
    maxima, and band x time means), which is all the gate heads need, and
  * the detector's own output after NMS (conf 0.001, IoU 0.65, as in test.py)
    together with the ground-truth boxes, so mAP with and without gating can be
    computed without running the detector again.
It also writes the cumulative FLOPs up to every layer (thop), used as the cost model.

Run from the LightYolo-SSO root:
  python Adaptive-LightYolo-SSO/src/extract_features.py --weights runs/frontier/sso_winner/weights/best.pt \
     --data rebuild-v2/configs/loc_hard_dicc.yaml --img 640 --bands 4 --out gate_cache/loc_hard_s0
Corrupted copies of val/test (packet loss, missing modality):
  ... --splits val,test --corrupt drop10 --out gate_cache/loc_hard_s0_drop10
"""
from __future__ import annotations
import argparse, copy, json, os, pickle, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import split_image_paths, read_labels, window_id, corrupt, load_yolov7

LAYERS_DEFAULT = "14,21,28,37"


def load_model(weights, device):
    return load_yolov7(weights, device)


def layer_flops(model, img, device):
    """Cumulative GFLOPs (2 x MACs, thop) after each layer of model.model, at img px."""
    from thop import profile
    x = torch.zeros(1, 3, img, img, device=device)
    y, out, per = [], x, []
    with torch.no_grad():
        for m in model.model:
            inp = out if m.f == -1 else (y[m.f] if isinstance(m.f, int) else [out if j == -1 else y[j] for j in m.f])
            arg = list(inp) if isinstance(inp, list) else inp
            try:
                macs, _ = profile(copy.deepcopy(m), inputs=(arg,), verbose=False)
            except Exception:
                macs = 0.0
            out = m(list(inp) if isinstance(inp, list) else inp)
            y.append(out)
            per.append(2.0 * macs / 1e9)
    cum = np.cumsum(per)
    return [float(v) for v in cum], float(cum[-1])


def preprocess(path, img, kind, n_bands):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    g = corrupt(g, kind, n_bands, window_id(path))
    h0 = g.shape[0]
    interp = cv2.INTER_AREA if img < h0 else cv2.INTER_LINEAR      # yolov7 load_image rule
    g = cv2.resize(g, (img, img), interpolation=interp)
    x = np.repeat(g[None], 3, axis=0).astype(np.float32) / 255.0  # grey image -> 3 identical channels
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="yolov7 data yaml (train/val/test)")
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--bands", type=int, default=4, help="modalities per image (4 IBRL, 2 LWSNDR)")
    ap.add_argument("--layers", default=LAYERS_DEFAULT)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--corrupt", default="none")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.65)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from utils.general import non_max_suppression
    dev = torch.device(f"cuda:{a.device}" if a.device != "cpu" and torch.cuda.is_available() else "cpu")
    model = load_model(a.weights, dev)
    layers = [int(v) for v in a.layers.split(",")]
    nc = int(model.nc) if hasattr(model, "nc") else int(model.model[-1].nc)
    os.makedirs(a.out, exist_ok=True)

    cum, total = layer_flops(model, a.img, dev)
    meta = dict(weights=a.weights, data=a.data, img=a.img, bands=a.bands, layers=layers, nc=nc,
                corrupt=a.corrupt, cum_gflops=cum, total_gflops=total,
                params=int(sum(p.numel() for p in model.parameters())),
                channels={L: None for L in layers}, hw={L: None for L in layers})
    print(f"model: {meta['params']:,} params, {total:.3f} GFLOPs at {a.img}px", flush=True)
    for L in layers:
        print(f"  layer {L}: cumulative {cum[L]:.3f} GFLOPs = {100 * cum[L] / total:.1f}%")

    store = {}
    def hook_for(L):
        def h(_m, _i, o):
            store[L] = o
        return h
    hooks = [model.model[L].register_forward_hook(hook_for(L)) for L in layers]

    for split in a.splits.split(","):
        paths = split_image_paths(a.data, split)
        t0 = time.time()
        rec = dict(ids=[], y=[], labels=[], dets=[],
                   feats={L: {"bm": [], "bx": [], "bt": []} for L in layers})
        for s in range(0, len(paths), a.batch):
            chunk = paths[s:s + a.batch]
            x = torch.from_numpy(np.stack([preprocess(p, a.img, a.corrupt, a.bands) for p in chunk])).to(dev)
            with torch.no_grad():
                pred = model(x)[0]
                if split != "train":
                    out = non_max_suppression(pred, conf_thres=a.conf, iou_thres=a.iou, multi_label=True)
                for L in layers:
                    f = store[L].float()
                    meta["channels"][L] = int(f.shape[1]); meta["hw"][L] = [int(f.shape[2]), int(f.shape[3])]
                    rec["feats"][L]["bm"].append(F.adaptive_avg_pool2d(f, (a.bands, 1))[..., 0].half().cpu().numpy())
                    rec["feats"][L]["bx"].append(F.adaptive_max_pool2d(f, (a.bands, 1))[..., 0].half().cpu().numpy())
                    rec["feats"][L]["bt"].append(F.adaptive_avg_pool2d(f, (a.bands, 4)).half().cpu().numpy())
            for i, p in enumerate(chunk):
                lab = read_labels(p)
                rec["ids"].append(window_id(p)); rec["y"].append(int(len(lab) > 0)); rec["labels"].append(lab)
                rec["dets"].append(out[i].cpu().numpy().astype(np.float32) if split != "train" else None)
            if (s // a.batch) % 50 == 0:
                print(f"  {split}: {s + len(chunk)}/{len(paths)}", flush=True)
        for L in layers:
            for k in ("bm", "bx", "bt"):
                rec["feats"][L][k] = np.concatenate(rec["feats"][L][k], 0)
        rec["y"] = np.array(rec["y"], np.int8)
        with open(os.path.join(a.out, f"{split}.pkl"), "wb") as f:
            pickle.dump(rec, f, protocol=4)
        print(f"{split}: {len(paths)} windows, {int(rec['y'].sum())} faulty "
              f"({100 * rec['y'].mean():.1f}%), {time.time() - t0:.0f}s", flush=True)

    for h in hooks:
        h.remove()
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
