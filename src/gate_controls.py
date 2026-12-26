"""Threshold and pooling controls on the cached features of extract_features.py (no detector is run, no detector is trained).

  A. standard      the headline policy re-run (gate at the chosen exit, threshold from the validation split, b = 1%)
  B. umbrella      same gates, high-confidence threshold (Tong et al. umbrella rule, delta = 5%)
  C. split         validation split cut in two stratified halves: half 1 chooses the gate's epoch, half 2 sets the
                   threshold (empirical b = 1% and umbrella), so selection and calibration use different windows
  D. pooling       every exit x pooling at b = 1% (release rates, not only AUROC), plus two controls for the band
                   pooling claim: global average+max (64 hidden) and global average+max with 256 hidden units
                   (about the parameter count of the band average+max gate)
  E. paired        full-detector true positives (conf >= 0.25, IoU >= 0.5, same class) and false positives that
                   gating removes, by fault type
  F. raw           raw-signal statistics (range, SD, largest step, largest deviation from the band median, maximum
                   over bands) with the threshold set on the TEST split; mAP with released windows emptied
  G. export        Python scores of the exported gate (detector seed 0, gate seed 0) on the cached test features,
                   to compare with the ONNX scores of the Pi graph

Run from the LightYolo-SSO root (GPU used if present):
  python Adaptive-LightYolo-SSO/src/gate_controls.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
      --data rebuild-v2/configs/loc_hard_dicc.yaml --gate gate_results/loc_hard_gate.pt --out gate_results/gate_controls_loc_hard
  python Adaptive-LightYolo-SSO/src/gate_controls.py --runs gate_cache/lwsndr_s0 --calib oof --sections A,B --out gate_results/gate_controls_loc_lwsndr
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import auroc, np_threshold
from backbone_gate import load_run, pooled, predict, evaluate, agg, head_gflops, POOLS

B = 0.01
DELTA = 0.05
CONF_TP = 0.25


# ----------------------------------------------------------------- helpers
class HeadH(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_gate(Xtr, ytr, Xsel, ysel, seed, hidden=64, epochs=40, dev="cpu", select=True):
    """backbone_gate.train_head with a free hidden width (identical for hidden = 64)."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=dev)
    va = torch.tensor((Xsel - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    net = HeadH(tr.shape[1], hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state = -1.0, None
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(tr), 256):
            idx = perm[i:i + 256].to(dev)
            opt.zero_grad(); lossf(net(tr[idx]), yt[idx]).backward(); opt.step()
        if not select:
            continue
        net.eval()
        with torch.no_grad():
            a = auroc(ysel, torch.sigmoid(net(va)).cpu().numpy())
        if a > best:
            best = a; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if select:
        net.load_state_dict(best_state)
    net.eval()
    return net, mu, sd


def pool2(rec, L, pool):
    if pool in ("gap_gmp", "gap_gmp_h256"):
        return np.concatenate([pooled(rec, L, "gap"), pooled(rec, L, "gmp")], 1)
    return pooled(rec, L, pool)


def binom_cdf(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k + 1))


def umbrella_k(n, b, delta):
    """Largest k with P(Binomial(n, b) <= k) <= delta; -1 if even k = 0 fails (then nothing may be released)."""
    k = -1
    while k + 1 < n and binom_cdf(k + 1, n, b) <= delta:
        k += 1
    return k


def thr_k(scores, y, k):
    """Release if score < t, with exactly the k lowest faulty scores below t (k = -1: release nothing)."""
    pf = np.sort(np.asarray(scores, float)[np.asarray(y).astype(bool)])
    if k < 0:
        return -np.inf
    return float(pf[k]) if k < len(pf) else float("inf")


def iou_xyxy(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    aa = np.prod(a[:, 2:] - a[:, :2], 1); bb = np.prod(b[:, 2:] - b[:, :2], 1)
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def window_matches(det, lab, img, conf=CONF_TP, iou=0.5):
    """Greedy class-matched TP assignment for one window. Returns (gt detected bool array, n false positives)."""
    nl = len(lab)
    hit = np.zeros(nl, bool)
    d = det[det[:, 4] >= conf] if det is not None and len(det) else np.zeros((0, 6), np.float32)
    if nl == 0:
        return hit, len(d)
    g = lab[:, 1:5] * img
    gt = np.concatenate([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], 1)
    fp = 0
    for j in np.argsort(-d[:, 4]):
        cand = np.where((lab[:, 0].astype(int) == int(d[j, 5])) & ~hit)[0]
        if len(cand):
            ious = iou_xyxy(d[j:j + 1, :4], gt[cand])[0]
            if ious.max() >= iou:
                hit[cand[ious.argmax()]] = True
                continue
        fp += 1
    return hit, fp


def oof_scores(XD, yD, Xte, hs, folds, dev, hidden=64):
    rs = np.random.RandomState(1000 + hs); fold = np.zeros(len(yD), int)
    for cls in (0, 1):
        idx = np.where(yD == cls)[0]; rs.shuffle(idx); fold[idx] = np.arange(len(idx)) % folds
    pv = np.zeros(len(yD))
    for k in range(folds):
        tr_, ho = fold != k, fold == k
        nk, mk, sk = train_gate(XD[tr_], yD[tr_], XD[ho], yD[ho], hs, hidden, dev=dev, select=False)
        pv[ho] = predict(nk, mk, sk, XD[ho], dev)
    net, mu, sd = train_gate(XD, yD, XD, yD, hs, hidden, dev=dev, select=False)
    return pv, predict(net, mu, sd, Xte, dev)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--pool", default="band_avgmax")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--calib", choices=("val", "oof"), default="val")
    ap.add_argument("--sections", default="A,B,C,D,E,F,G")
    ap.add_argument("--data", default="", help="data yaml, for the test images of section F")
    ap.add_argument("--gate", default="", help="exported gate (backbone_gate.py *_gate.pt), for section G")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = set(a.sections.split(","))
    t0 = time.time()
    runs = [load_run(d) for d in a.runs]
    meta = runs[0][0]; nc, img, total = int(meta["nc"]), int(meta["img"]), float(meta["total_gflops"])
    cum = meta["cum_gflops"]; C = {int(k): v for k, v in meta["channels"].items()}; HW = {int(k): v for k, v in meta["hw"].items()}
    L, pool = a.layer, a.pool
    R = dict(runs=a.runs, layer=L, pool=pool, b=B, delta=DELTA, calib=a.calib)

    def cost(Lx, poolx, rel, dim, hidden=64):
        h = head_gflops(dim, C[Lx], HW[Lx], "band_avgmax" if poolx in ("band_avgmax", "gap_gmp", "gap_gmp_h256") else poolx, hidden)
        return np.where(rel, (cum[Lx] + h) / total, (total + h) / total)

    def fit(r, Lx, poolx, hs, hidden=64):
        Xtr, Xva, Xte = (pool2(r[s], Lx, poolx) for s in ("train", "val", "test"))
        if a.calib == "oof":
            XD = np.concatenate([Xtr, Xva]); yD = np.concatenate([r["train"]["y"], r["val"]["y"]])
            pv, pt = oof_scores(XD, yD, Xte, hs, 5, dev, hidden)
            return pv, yD, pt, Xte.shape[1]
        net, mu, sd = train_gate(Xtr, r["train"]["y"], Xva, r["val"]["y"], hs, hidden, dev=dev)
        return predict(net, mu, sd, Xva, dev), r["val"]["y"], predict(net, mu, sd, Xte, dev), Xte.shape[1]

    # ---------------- A, B, E: the headline gate, its umbrella threshold, and paired detections
    if S & {"A", "B", "E"}:
        resA, resB, cnt, paired = [], [], [], []
        for ri, (m, r) in enumerate(runs):
            t_ = r["test"]; y = t_["y"].astype(bool)
            for hs in range(a.head_seeds):
                pv, yv, pt, dim = fit(r, L, pool, hs)
                nf = int(np.asarray(yv).sum())
                t = np_threshold(pv, yv, B); rel = pt < t
                e = evaluate(t_, nc, img, rel, cost(L, pool, rel, dim)); e["released_faulty_n"] = int(rel[y].sum())
                resA.append(e); cnt.append(int(rel[y].sum()))
                ku = umbrella_k(nf, B, DELTA); tu = thr_k(pv, yv, ku); relu = pt < tu
                eu = evaluate(t_, nc, img, relu, cost(L, pool, relu, dim)); eu["k"] = ku; eu["released_faulty_n"] = int(relu[y].sum())
                resB.append(eu)
                if "E" in S and t_["dets"][0] is not None:
                    tp = np.zeros(nc); tp_lost = np.zeros(nc); gt_lost = np.zeros(nc); fp_c = fp_f = 0; win_tp = 0
                    for det, lab, rl in zip(t_["dets"], t_["labels"], rel):
                        hit, fp = window_matches(det, lab, img)
                        for c, h in zip(lab[:, 0].astype(int), hit):
                            tp[c] += h
                            if rl:
                                tp_lost[c] += h; gt_lost[c] += 1
                        if rl:
                            if len(lab):
                                fp_f += fp; win_tp += int(hit.any())
                            else:
                                fp_c += fp
                    paired.append(dict(tp_full=tp.tolist(), tp_removed=tp_lost.tolist(), gt_in_released=gt_lost.tolist(),
                                       fp_removed_fault_free=fp_c, fp_removed_faulty=fp_f,
                                       released_faulty_windows_with_tp=win_tp))
                print(f"run {ri} seed {hs}: n_f {nf}  b=1% released faulty {int(rel[y].sum())}/{int(y.sum())}, clean "
                      f"{rel[~y].mean():.3f}; umbrella k={ku} released faulty {int(relu[y].sum())}, clean {relu[~y].mean():.3f}", flush=True)
        R["A_standard"] = agg(resA); R["A_released_faulty_counts"] = cnt
        R["B_umbrella"] = agg(resB)
        if paired:
            R["E_paired"] = {k: (np.mean([p[k] for p in paired], 0).tolist() if isinstance(paired[0][k], list)
                                 else float(np.mean([p[k] for p in paired]))) for k in paired[0]}
            R["E_paired"]["conf"] = CONF_TP

    # ---------------- C: selection and calibration on different halves of the validation split
    if "C" in S and a.calib == "val":
        resC, resCu = [], []
        for ri, (m, r) in enumerate(runs):
            t_ = r["test"]; y = t_["y"].astype(bool); yv = r["val"]["y"].astype(int)
            Xtr, Xva, Xte = (pool2(r[s], L, pool) for s in ("train", "val", "test"))
            for hs in range(a.head_seeds):
                rs = np.random.RandomState(2000 + hs); half = np.zeros(len(yv), bool)
                for cls in (0, 1):
                    idx = np.where(yv == cls)[0]; rs.shuffle(idx); half[idx[: len(idx) // 2]] = True
                net, mu, sd = train_gate(Xtr, r["train"]["y"], Xva[half], yv[half], hs, dev=dev)
                pv2, pt = predict(net, mu, sd, Xva[~half], dev), predict(net, mu, sd, Xte, dev)
                t = np_threshold(pv2, yv[~half], B); rel = pt < t
                e = evaluate(t_, nc, img, rel, cost(L, pool, rel, Xte.shape[1])); e["released_faulty_n"] = int(rel[y].sum())
                e["n_f_calibration"] = int(yv[~half].sum()); resC.append(e)
                ku = umbrella_k(int(yv[~half].sum()), B, DELTA); tu = thr_k(pv2, yv[~half], ku); relu = pt < tu
                eu = evaluate(t_, nc, img, relu, cost(L, pool, relu, Xte.shape[1])); eu["k"] = ku
                eu["released_faulty_n"] = int(relu[y].sum()); resCu.append(eu)
        R["C_split_empirical"] = agg(resC); R["C_split_umbrella"] = agg(resCu)

    # ---------------- D: every exit x pooling at b = 1%, with the two global average+max controls
    if "D" in S:
        D = {}
        for Lx in [int(v) for v in meta["layers"]]:
            for px in POOLS + ["gap_gmp", "gap_gmp_h256"]:
                hidden = 256 if px.endswith("h256") else 64
                rows = []
                for ri, (m, r) in enumerate(runs):
                    t_ = r["test"]; y = t_["y"].astype(bool)
                    for hs in range(a.head_seeds):
                        pv, yv, pt, dim = fit(r, Lx, px, hs, hidden)
                        t = np_threshold(pv, yv, B); rel = pt < t; rv = pv < t
                        c = cost(Lx, px, rel, dim, hidden)
                        rows.append(dict(auroc_val=auroc(yv, pv), auroc_test=auroc(y, pt), release_clean=float(rel[~y].mean()),
                                         release_faulty=float(rel[y].mean()), saving=float(1 - c.mean()),
                                         val_saving=float(1 - cost(Lx, px, rv, dim, hidden).mean())))
                D[f"{Lx}|{px}"] = dict(agg(rows), dim=int(dim), params=int(dim * hidden + 2 * hidden + 1))
                v = D[f"{Lx}|{px}"]
                print(f"D layer {Lx:>2} {px:<13} params {v['params']:>6}  AUROC {v['auroc_test']['mean']:.4f}  "
                      f"r_c {v['release_clean']['mean']:.3f}  r_f {v['release_faulty']['mean']:.4f}  saving {v['saving']['mean']:.3f}", flush=True)
        R["D_pooling"] = D

    # ---------------- F: raw-signal statistics, threshold on the test split
    if "F" in S and a.data:
        import cv2
        from gate_common import split_image_paths, window_id
        paths = {window_id(p): p for p in split_image_paths(a.data, "test")}
        t_ = runs[0][1]["test"]; ids = t_["ids"]; y = t_["y"].astype(bool)
        nb = int(meta["bands"]); stats = {k: [] for k in ("range", "sd", "max_step", "max_dev")}
        for i in ids:
            g = cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE).astype(float)
            H, W = g.shape; X = g[:: H // nb, :: W // 64][:nb, :64]                    # bands x 64 readings
            stats["range"].append((X.max(1) - X.min(1)).max()); stats["sd"].append(X.std(1).max())
            stats["max_step"].append(np.abs(np.diff(X, axis=1)).max())
            stats["max_dev"].append(np.abs(X - np.median(X, 1, keepdims=True)).max())
        F_ = {}
        for k, s in stats.items():
            s = np.array(s); t = np.sort(s[y])[int(np.floor(B * y.sum()))]; rel = s < t
            res = [evaluate(r["test"], nc, img, rel, np.where(rel, 0.0, 1.0)) for m, r in runs]
            F_[k] = dict(agg(res), auroc=auroc(y, s))
            print(f"F {k:<8} AUROC {F_[k]['auroc']:.3f}  r_c {rel[~y].mean():.3f}  r_f {rel[y].mean():.4f}  "
                  f"mAP@0.5 {F_[k]['map50']['mean']:.4f}", flush=True)
        R["F_raw"] = F_

    # ---------------- G: Python scores of the exported gate on the cached test features
    if "G" in S and a.gate and os.path.exists(a.gate):
        try:
            gk = torch.load(a.gate, map_location="cpu", weights_only=False)
        except TypeError:                                   # PyTorch < 1.13
            gk = torch.load(a.gate, map_location="cpu")
        Xte = pooled(runs[0][1]["test"], int(gk["layer"]), gk["pool"])
        net = HeadH(Xte.shape[1], int(gk.get("hidden", 64))); net.load_state_dict(gk["state"]); net.eval()
        pt = predict(net, gk["mu"], gk["sd"], Xte, "cpu")
        np.savez_compressed(a.out + "_export_python_scores.npz", ids=np.array(runs[0][1]["test"]["ids"]), p=pt,
                            y=runs[0][1]["test"]["y"], threshold=float(gk["threshold"]))
        y = runs[0][1]["test"]["y"].astype(bool); rel = pt < float(gk["threshold"])
        R["G_export_python"] = dict(release_clean=float(rel[~y].mean()), released_faulty=int(rel[y].sum()))

    R["runtime_s"] = round(time.time() - t0, 1)
    json.dump(R, open(a.out + ".json", "w"), indent=1, default=float)
    print("saved", a.out + ".json")


if __name__ == "__main__":
    main()
