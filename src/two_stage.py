"""Two-stage calibrated exit (signal pre-gate + band-pooled backbone gate), on the cached features of
extract_features.py. No detector is run or trained.

Stage 1  a gradient-boosting gate on 11 hand-built statistics of each band of the raw 4 x 64 window (read from the
         benchmark image) runs before the detector; windows scoring below t1 are released at almost no cost.
Stage 2  the band-pooled gate at exit layer L (band average + max) runs on the remaining windows; those scoring below
         t2 are released after layers 0..L; the rest run the full detector.
Both thresholds share one budget: on the faulty validation windows at most k = floor(b n_f) fall below the thresholds in
total, and the split k1 + k2 = k that maximises the validation saving at pi = 0.45 is used (empirical rule, b = 1%);
the umbrella rank k = 2 is reported too.

Sections
  MAIN  standard protocol (gates fitted on training, epoch/exit/split chosen and thresholds set on validation),
        three detectors x three band-gate seeds; also stage 1 alone and stage 2 alone under the same rule
  IND   band gates fitted on 10,000 training windows, epoch and exit chosen on the other 1,745, thresholds on validation
  LOFO  each fault type removed from training and validation before both gates are fitted and calibrated

Run from the LightYolo-SSO root:
  python Adaptive-LightYolo-SSO/src/two_stage.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
      --data rebuild-v2/configs/loc_hard_dicc.yaml --types Adaptive-LightYolo-SSO/src/window_fault_types.json \
      --out gate_results/two_stage_loc_hard.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import auroc
from backbone_gate import load_run, predict, evaluate, agg, head_gflops
from gate_controls import train_gate, pool2, umbrella_k, window_matches
from sklearn.ensemble import HistGradientBoostingClassifier

B, DELTA, PI = 0.01, 0.05, 0.45
TYPES = ["spike", "stuck", "drift", "noise"]
C1 = 2.4e-5          # stage-1 cost as a share of the detector: ~2,400 comparisons + ~12,000 arithmetic operations


# ----------------------------------------------------------------- stage 1: raw-signal gradient boosting
def raw_signals(a, ids_needed):
    if a.raw_npz:
        z = np.load(a.raw_npz); pos = {k: i for i, k in enumerate(z["ids"].tolist())}
        return {i: z["x"][pos[i]].astype(np.float64) for i in ids_needed}
    import cv2
    from gate_common import split_image_paths, window_id
    out = {}
    for split in ("train", "val", "test"):
        for p in split_image_paths(a.data, split):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE); assert g.shape == (256, 256), (p, g.shape)
            out[window_id(p)] = g[0:256:64, 0:256:4].astype(np.float64)
    missing = set(ids_needed) - set(out); assert not missing, f"{len(missing)} windows without an image"
    return out


def feats(x):
    t = np.arange(64) - 31.5; f = []
    for m in range(4):
        s = x[:, m]; med = np.median(s, 1, keepdims=True); sd = s.std(1); d = np.diff(s, axis=1)
        slope = (s * t).sum(1) / (t * t).sum(); res = s - s.mean(1, keepdims=True) - slope[:, None] * t
        eq = (d == 0).astype(int); run = np.zeros(len(s)); cur = np.zeros(len(s))
        for j in range(63):
            cur = (cur + 1) * eq[:, j]; run = np.maximum(run, cur)
        w = np.lib.stride_tricks.sliding_window_view(s, 8, axis=1).std(-1)
        f += [sd, np.ptp(s, 1), np.abs(d).max(1), np.abs(s - med).max(1), slope, res.std(1), run,
              w.max(1), np.median(w, 1), w.max(1) / (np.median(w, 1) + 0.5), np.abs(d).max(1) / (np.median(np.abs(d), 1) + 0.5)]
    return np.stack(f, 1)


def fit_gb(F, y):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, early_stopping=False).fit(F, y)


# ----------------------------------------------------------------- joint calibration
def kth(scores_faulty, k):
    s = np.sort(scores_faulty)
    if k < 0:
        return -np.inf
    return float(s[k]) if k < len(s) else np.inf


def joint(s1, s2, y, k, cL, cF, pi=PI):
    """Thresholds (t1, t2) with at most k faulty windows of (s1, s2, y) released in total; the split k1 + k2 = k that
    minimises the expected cost at pi. Returns (cost, t1, t2, k1)."""
    y = y.astype(bool); best = None
    if k < 0:
        return (None, -np.inf, -np.inf, -1)
    for k1 in range(-1, k + 1):
        t1 = kth(s1[y], k1); r1 = s1 < t1
        k2 = k - int((r1 & y).sum())
        if k2 < 0:
            continue
        rest = ~r1; t2 = kth(s2[rest & y], k2); r2 = rest & (s2 < t2)
        cost = np.where(r1, C1, np.where(r2, C1 + cL, C1 + cF))
        c = (1 - pi) * cost[~y].mean() + pi * cost[y].mean()
        if best is None or c < best[0]:
            best = (c, t1, t2, k1)
    return best


def prev_saving(cost, y, pis=(0.45, 0.1, 0.01)):
    y = y.astype(bool)
    return {str(p): float(1 - ((1 - p) * cost[~y].mean() + p * cost[y].mean())) for p in pis}


def paired(test, rel, nc, img):
    tp = np.zeros(nc); tp_lost = np.zeros(nc); gt_lost = np.zeros(nc); fp_c = 0
    for det, lab, rl in zip(test["dets"], test["labels"], rel):
        hit, fp = window_matches(det, lab, img)
        for c, h in zip(lab[:, 0].astype(int), hit):
            tp[c] += h
            if rl:
                tp_lost[c] += h; gt_lost[c] += 1
        if rl and not len(lab):
            fp_c += fp
    return dict(tp_full=tp.tolist(), tp_removed=tp_lost.tolist(), gt_in_released=gt_lost.tolist(), fp_removed_fault_free=float(fp_c))


def mean_dicts(ds):
    return {k: (np.mean([d[k] for d in ds], 0).tolist() if isinstance(ds[0][k], list) else float(np.mean([d[k] for d in ds])))
            for k in ds[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default="rebuild-v2/configs/loc_hard_dicc.yaml")
    ap.add_argument("--raw-npz", default="", help="testing only: raw signals from an npz instead of the images")
    ap.add_argument("--types", default="Adaptive-LightYolo-SSO/src/window_fault_types.json")
    ap.add_argument("--sections", default="MAIN,IND,LOFO")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--pool", default="band_avgmax")
    ap.add_argument("--n-fit", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = set(a.sections.split(",")); t0 = time.time()
    runs = [load_run(d) for d in a.runs]
    meta = runs[0][0]; nc, img, total = int(meta["nc"]), int(meta["img"]), float(meta["total_gflops"])
    cum = meta["cum_gflops"]; C = {int(k): v for k, v in meta["channels"].items()}
    HW = {int(k): v for k, v in meta["hw"].items()}; layers = [int(v) for v in meta["layers"]]
    R = dict(runs=a.runs, b=B, delta=DELTA, pi=PI, stage1_cost=C1, pool=a.pool, device=dev)

    r0 = runs[0][1]
    ids = {s: list(r0[s]["ids"]) for s in ("train", "val", "test")}
    for m, r in runs[1:]:
        for s in ids:
            assert list(r[s]["ids"]) == ids[s], "window order differs between runs"
    sig = raw_signals(a, sum(ids.values(), []))
    F = {s: feats(np.stack([sig[i] for i in ids[s]])) for s in ids}
    y = {s: r0[s]["y"].astype(int) for s in ids}
    print(f"stage-1 features {F['train'].shape}, {time.time() - t0:.0f}s", flush=True)

    def costs(L):
        dim = pool2(r0["test"], L, a.pool).shape[1]
        h = head_gflops(dim, C[L], HW[L], a.pool, 64)
        return (cum[L] + h) / total, (total + h) / total

    def gb_scores(keep_tr=None):
        kt = np.ones(len(y["train"]), bool) if keep_tr is None else keep_tr
        m = fit_gb(F["train"][kt], y["train"][kt])
        return {s: m.predict_proba(F[s])[:, 1] for s in ("val", "test")}

    def run_protocol(fit_sel, keep=None, choose_exit=True, tag=""):
        """fit_sel(r, L, hs) -> (val scores, test scores) of the band gate; returns per-run x seed results."""
        g = gb_scores(None if keep is None else keep["train"])
        kv = np.ones(len(y["val"]), bool) if keep is None else keep["val"]
        s1v, s1t = g["val"][kv], g["test"]; yv = y["val"][kv]; yt = y["test"].astype(bool)
        nf = int(yv.sum()); k = int(np.floor(B * nf)); ku = umbrella_k(nf, B, DELTA)
        cand = layers if choose_exit else [21]
        scores = {}
        for ri, (m, r) in enumerate(runs):
            for L in cand:
                for hs in range(a.head_seeds):
                    pv, pt = fit_sel(r, L, hs, keep)
                    scores[(ri, L, hs)] = (pv[kv] if len(pv) == len(kv) else pv, pt)
        def val_cost(L):
            cL, cF = costs(L)
            return np.mean([joint(s1v, scores[(ri, L, hs)][0], yv, k, cL, cF)[0]
                            for ri in range(len(runs)) for hs in range(a.head_seeds)])
        Lb = min(cand, key=val_cost); cL, cF = costs(Lb)
        out = {"chosen_layer": Lb, "k": k, "k_umbrella": ku, "n_f_val": nf}
        for rule, kk in (("empirical", k), ("umbrella", ku)):
            ev, pr, sp, extra = [], [], [], []
            for ri, (m, r) in enumerate(runs):
                t_ = r["test"]
                for hs in range(a.head_seeds):
                    pv, pt = scores[(ri, Lb, hs)]
                    c_, t1, t2, k1 = joint(s1v, pv, yv, kk, cL, cF)
                    r1 = s1t < t1; r2 = ~r1 & (pt < t2); rel = r1 | r2
                    cost = np.where(r1, C1, np.where(r2, C1 + cL, C1 + cF))
                    e = evaluate(t_, nc, img, rel, cost); e["released_faulty_n"] = int(rel[yt].sum())
                    e["stage1_clean"] = float(r1[~yt].mean()); e["stage2_clean"] = float(r2[~yt].mean())
                    e["stage1_faulty_n"] = int(r1[yt].sum()); e["k1"] = int(k1)
                    ev.append(e); sp.append(prev_saving(cost, yt))
                    if rule == "empirical" and t_["dets"][0] is not None and keep is None:
                        pr.append(paired(t_, rel, nc, img))
                    if keep is not None:
                        extra.append(rel)
            res = dict(agg(ev), prevalence={p: {"mean": float(np.mean([d[p] for d in sp])),
                                                 "sd": float(np.std([d[p] for d in sp], ddof=1))} for p in sp[0]})
            if pr:
                res["paired"] = mean_dicts(pr)
            if extra:
                res["_rel"] = extra
            out[rule] = res
        e = out["empirical"]
        print(f"{tag} exit {Lb}: r_c {e['release_clean']['mean']:.3f} (stage 1 {e['stage1_clean']['mean']:.3f}) "
              f"r_f {e['release_faulty']['mean']:.4f} mAP {e['map50']['mean']:.4f} saving45 "
              f"{e['prevalence']['0.45']['mean']:.3f} saving10 {e['prevalence']['0.1']['mean']:.3f}; umbrella r_c "
              f"{out['umbrella']['release_clean']['mean']:.3f} r_f {out['umbrella']['release_faulty']['mean']:.4f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        return out, s1v, s1t, yv

    def std_fit(r, L, hs, keep=None):
        Xtr, Xva, Xte = (pool2(r[s], L, a.pool) for s in ("train", "val", "test"))
        ytr, yva = r["train"]["y"].astype(int), r["val"]["y"].astype(int)
        kt = np.ones(len(ytr), bool) if keep is None else keep["train"]
        kv = np.ones(len(yva), bool) if keep is None else keep["val"]
        net, mu, sd = train_gate(Xtr[kt], ytr[kt], Xva[kv], yva[kv], hs, dev=dev)
        return predict(net, mu, sd, Xva, dev), predict(net, mu, sd, Xte, dev)

    # ---------------- MAIN
    if "MAIN" in S:
        out, s1v, s1t, yv = run_protocol(std_fit, tag="MAIN two-stage")
        R["MAIN"] = out
        # stage 1 alone (external gate, own threshold under the same rule)
        yt = y["test"].astype(bool); single = {}
        for rule, kk in (("empirical", out["k"]), ("umbrella", out["k_umbrella"])):
            t1 = kth(s1v[yv.astype(bool)], kk); rel = s1t < t1
            ev = [evaluate(r["test"], nc, img, rel, np.where(rel, C1, C1 + 1.0)) for m, r in runs]
            single[rule] = dict(agg(ev), auroc_test=auroc(yt, s1t), auroc_val=auroc(yv, s1v),
                                prevalence=prev_saving(np.where(rel, C1, C1 + 1.0), yt))
        R["STAGE1_ONLY"] = single
        print(f"stage 1 alone: AUROC {single['empirical']['auroc_test']:.4f} r_c "
              f"{single['empirical']['release_clean']['mean']:.3f} r_f {single['empirical']['release_faulty']['mean']:.4f}",
              flush=True)

    # ---------------- IND
    if "IND" in S:
        def ind_fit(r, L, hs, keep=None):
            ytr = r["train"]["y"].astype(int); rs = np.random.RandomState(3000); sel = np.zeros(len(ytr), bool)
            n_sel = len(ytr) - a.n_fit
            for cls in (0, 1):
                idx = np.where(ytr == cls)[0]; rs.shuffle(idx); sel[idx[: int(round(n_sel * len(idx) / len(ytr)))]] = True
            Xtr, Xva, Xte = (pool2(r[s], L, a.pool) for s in ("train", "val", "test"))
            net, mu, sd = train_gate(Xtr[~sel], ytr[~sel], Xtr[sel], ytr[sel], hs, dev=dev)
            return predict(net, mu, sd, Xva, dev), predict(net, mu, sd, Xte, dev)
        out, *_ = run_protocol(ind_fit, tag="IND two-stage")
        R["IND"] = out

    # ---------------- LOFO
    if "LOFO" in S:
        ft = {k: set(v) for k, v in json.load(open(a.types)).items()}
        ty = {s: [ft.get(i, set()) for i in ids[s]] for s in ids}
        for s in ids:
            assert (np.array([len(v) > 0 for v in ty[s]]) == y[s].astype(bool)).all(), "type map mismatch"
        te = ty["test"]; LO = {}
        for t in TYPES:
            keep = {s: np.array([(len(v) == 0) or (t not in v) for v in ty[s]]) for s in ("train", "val")}
            out, *_ = run_protocol(std_fit, keep=keep, choose_exit=False, tag=f"LOFO {t}")
            masks = dict(clean=np.array([len(v) == 0 for v in te]),
                         pure=np.array([len(v) > 0 and v == {t} for v in te]),
                         seen=np.array([len(v) > 0 and t not in v for v in te]))
            rels = out["empirical"].pop("_rel"); out["umbrella"].pop("_rel", None)
            LO[t] = {k: {"mean": float(np.mean([r_[m_].mean() for r_ in rels])),
                         "sd": float(np.std([r_[m_].mean() for r_ in rels], ddof=1))} for k, m_ in masks.items()}
            LO[t]["n"] = {k: int(v.sum()) for k, v in masks.items()}
            print(f"LOFO {t}: clean {LO[t]['clean']['mean']:.3f} pure {LO[t]['pure']['mean']:.4f} "
                  f"seen {LO[t]['seen']['mean']:.4f}", flush=True)
        R["LOFO"] = LO

    R["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
