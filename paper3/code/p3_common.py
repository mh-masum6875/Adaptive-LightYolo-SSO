"""Shared helpers for the Paper 3 kit (clean-window gate on WSN-YOLO).

All scripts run from the yolov7 repository root (~/yolov7_maidul) so that
`models` and `utils` import from the same code that trained WSN-YOLO.
Tested with PyTorch 1.11 (DICC env yolov7_maidul) and PyTorch 2.x.
"""
from __future__ import annotations
import os, glob, hashlib
import numpy as np
import yaml

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------- model loading
def load_yolov7(weights, device="cpu"):
    """Same as yolov7 models.experimental.attempt_load for one checkpoint (EMA if present,
    FP32, fused, eval), but also works on PyTorch >= 2.6, where torch.load defaults to
    weights_only=True."""
    import torch, torch.nn as nn
    try:
        ck = torch.load(weights, map_location=device, weights_only=False)
    except TypeError:                      # PyTorch < 1.13 has no weights_only argument
        ck = torch.load(weights, map_location=device)
    model = (ck.get("ema") or ck["model"]).float().fuse().eval()
    from models.common import Conv
    for m in model.modules():
        if type(m) in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU):
            m.inplace = True
        elif type(m) is nn.Upsample:
            m.recompute_scale_factor = None
        elif type(m) is Conv:
            m._non_persistent_buffers_set = set()
    return model


# ----------------------------------------------------------------- dataset paths
def split_image_paths(data_yaml: str, split: str) -> list[str]:
    """Image paths for train/val/test, read the same way yolov7 reads a data yaml:
    a .txt file of paths (relative paths resolved against the txt folder) or a folder."""
    d = yaml.safe_load(open(data_yaml))
    v = d[split]
    v = v if isinstance(v, list) else [v]
    out = []
    for p in v:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(IMG_EXT))
        elif os.path.isfile(p):
            base = os.path.dirname(os.path.abspath(p))
            for line in open(p):
                s = line.strip()
                if not s:
                    continue
                if s.startswith("./"):
                    s = os.path.join(base, s[2:])
                elif not os.path.isabs(s):
                    s = os.path.join(base, s)
                out.append(s)
        else:
            raise FileNotFoundError(f"{split}: {p}")
    return out


def label_path(img_path: str) -> str:
    """Same rule as yolov7 img2label_paths."""
    sa, sb = os.sep + "images" + os.sep, os.sep + "labels" + os.sep
    root, _ = os.path.splitext(img_path)
    return (root + ".txt").replace(sa, sb, 1) if sa in img_path else root + ".txt"


def read_labels(img_path: str) -> np.ndarray:
    """(n,5) array of class, cx, cy, w, h (normalised); empty -> fault-free window."""
    lp = label_path(img_path)
    if not os.path.exists(lp):
        return np.zeros((0, 5), np.float32)
    rows = [l.split() for l in open(lp) if l.strip()]
    if not rows:
        return np.zeros((0, 5), np.float32)
    return np.array(rows, dtype=np.float32)[:, :5]


def window_id(img_path: str) -> str:
    return os.path.splitext(os.path.basename(img_path))[0]


# ----------------------------------------------------------------- corruptions
def _rng_for(name: str, tag: str) -> np.random.Generator:
    h = int(hashlib.md5((name + "|" + tag).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def corrupt(gray: np.ndarray, kind: str, n_bands: int, name: str, t_len: int = 64) -> np.ndarray:
    """Deployment corruptions applied to the rendered window image (H x W uint8).
    Geometry follows WSN-FaultBench: modality m owns an equal horizontal band,
    time step t owns an equal column block.

    drop<p>  : packet loss. A fraction p of time steps (all modalities, since one
               packet carries one reading of every sensor) is lost and filled by
               sample-and-hold, i.e. the previous step is repeated.
    miss<k>  : modality k missing for the whole window, filled with that band's
               window mean (mean imputation).
    """
    if kind in ("", "none", None):
        return gray
    g = gray.copy()
    H, W = g.shape
    cw = W // t_len
    if kind.startswith("drop"):
        p = float(kind[4:]) / 100.0
        rng = _rng_for(name, kind)
        lost = rng.random(t_len) < p
        lost[0] = False
        for t in range(1, t_len):
            if lost[t]:
                g[:, t * cw:(t + 1) * cw] = g[:, (t - 1) * cw:t * cw]
        return g
    if kind.startswith("miss"):
        k = int(kind[4:])
        bh = H // n_bands
        band = g[k * bh:(k + 1) * bh, :]
        g[k * bh:(k + 1) * bh, :] = np.uint8(np.clip(np.round(band.mean()), 0, 255))
        return g
    raise ValueError(kind)


# ----------------------------------------------------------------- yolov7 mAP (same as test.py)
def detection_stats(preds, labels, img_size):
    """preds: list of (n,6) arrays x1 y1 x2 y2 conf cls in input pixels.
    labels: list of (m,5) arrays cls cx cy w h normalised.
    Returns the stats list that yolov7 test.py passes to ap_per_class."""
    import torch
    from utils.general import box_iou, xywh2xyxy
    iouv = torch.linspace(0.5, 0.95, 10)
    niou = iouv.numel()
    stats = []
    for pred, lab in zip(preds, labels):
        pred = torch.as_tensor(pred, dtype=torch.float32).reshape(-1, 6)
        lab = torch.as_tensor(lab, dtype=torch.float32).reshape(-1, 5)
        nl = len(lab)
        tcls = lab[:, 0].tolist() if nl else []
        if len(pred) == 0:
            if nl:
                stats.append((torch.zeros(0, niou, dtype=torch.bool), torch.Tensor(), torch.Tensor(), tcls))
            continue
        correct = torch.zeros(pred.shape[0], niou, dtype=torch.bool)
        if nl:
            detected = []
            tcls_tensor = lab[:, 0]
            tbox = xywh2xyxy(lab[:, 1:5] * img_size)
            for cls in torch.unique(tcls_tensor):
                ti = (cls == tcls_tensor).nonzero(as_tuple=False).view(-1)
                pi = (cls == pred[:, 5]).nonzero(as_tuple=False).view(-1)
                if pi.shape[0]:
                    ious, i = box_iou(pred[pi, :4], tbox[ti]).max(1)
                    detected_set = set()
                    for j in (ious > iouv[0]).nonzero(as_tuple=False):
                        d = ti[i[j]]
                        if d.item() not in detected_set:
                            detected_set.add(d.item())
                            detected.append(d)
                            correct[pi[j]] = ious[j] > iouv
                            if len(detected) == nl:
                                break
        stats.append((correct, pred[:, 4], pred[:, 5], tcls))
    return stats


def map_from(preds, labels, img_size, nc):
    """mAP@0.5, mAP@0.5:0.95 and per-class AP@0.5, computed exactly as yolov7 test.py."""
    import torch
    import utils.general  # noqa: F401  (import order matters: general before metrics, as in test.py)
    from utils.metrics import ap_per_class
    stats = detection_stats(preds, labels, img_size)
    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    out = {"map50": 0.0, "map": 0.0, "ap50_per_class": [0.0] * nc}
    if len(stats) and stats[0].any():
        p, r, ap, f1, ap_class = ap_per_class(*stats)
        ap50 = ap[:, 0]
        out["map50"] = float(ap50.mean())
        out["map"] = float(ap.mean(1).mean())
        per = [0.0] * nc
        for c, v in zip(ap_class, ap50):
            per[int(c)] = float(v)
        out["ap50_per_class"] = per
    return out


# ----------------------------------------------------------------- binary metrics
def auroc(y, s) -> float:
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ss = s[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def np_threshold(p_fault_val, faulty_val, budget):
    """Neyman-Pearson style threshold: the largest t such that at most a fraction
    `budget` of FAULTY validation windows have p_fault < t (i.e. would be released).
    Release rule: p_fault < t."""
    pf = np.sort(np.asarray(p_fault_val, float)[np.asarray(faulty_val).astype(bool)])
    if len(pf) == 0:
        return 0.0
    k = int(np.floor(budget * len(pf)))
    return float(pf[k]) if k < len(pf) else float("inf")
