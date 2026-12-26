"""Raw-gate mAP, separate selection and calibration, and unseen fault types, on the cached features of extract_features.py (no detector is run or trained).

  RAW   mAP@0.5, mAP@0.5:0.95, and paired true-positive / false-positive counts when the learned raw-signal gates
        (1D-CNN, three seeds; gradient boosting) release the test windows listed in --released
  IND   selection separated from calibration: the training split is cut (stratified, fixed seed) into a fitting part
        and a selection part; gates are fitted on the first, and the epoch, the pooling, and the exit are chosen on the
        second; the threshold is then set on the whole validation split, which played no part in fitting or choosing
        the gate (empirical b = 1% and umbrella k). The detector checkpoints are the same three WSN-YOLO seeds as before.
  LOFO  leave-one-fault-type-out for the band gate (layer 21, band average+max): training and validation windows that
        contain the held-out fault type are removed before fitting, epoch choice and calibration; test release rates
        are reported for fault-free windows and for faulty windows whose faults are all of the held-out type ('pure'),
        contain it ('any'), or do not contain it ('seen'). The detector itself was trained on all four types.

Run from the LightYolo-SSO root (GPU used if present, CPU works):
  module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
  export PYTHONPATH="$PWD/rebuild-v2:$PWD"
  python Adaptive-LightYolo-SSO/src/gate_protocols.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
      --released Adaptive-LightYolo-SSO/src/rawgate_released_test_ids.json --types Adaptive-LightYolo-SSO/src/window_fault_types.json \
      --out gate_results/gate_protocols_loc_hard.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import auroc, np_threshold
from backbone_gate import load_run, predict, evaluate, agg, head_gflops, POOLS
from gate_controls import train_gate, pool2, umbrella_k, thr_k, window_matches

B, DELTA = 0.01, 0.05
TYPES = ["spike", "stuck", "drift", "noise"]


def paired(test, rel, nc, img):
    """Full-detector true positives (conf >= 0.25, IoU >= 0.5, same class) and false positives removed by release."""
    tp = np.zeros(nc); tp_lost = np.zeros(nc); gt_lost = np.zeros(nc); fp_c = fp_f = 0
    for det, lab, rl in zip(test["dets"], test["labels"], rel):
        hit, fp = window_matches(det, lab, img)
        for c, h in zip(lab[:, 0].astype(int), hit):
            tp[c] += h
            if rl:
                tp_lost[c] += h; gt_lost[c] += 1
        if rl:
            if len(lab):
                fp_f += fp
            else:
                fp_c += fp
    return dict(tp_full=tp.tolist(), tp_removed=tp_lost.tolist(), gt_in_released=gt_lost.tolist(),
                fp_removed_fault_free=float(fp_c), fp_removed_faulty=float(fp_f))


def mean_dicts(ds):
    return {k: (np.mean([d[k] for d in ds], 0).tolist() if isinstance(ds[0][k], list) else float(np.mean([d[k] for d in ds])))
            for k in ds[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--released", default="Adaptive-LightYolo-SSO/src/rawgate_released_test_ids.json")
    ap.add_argument("--types", default="Adaptive-LightYolo-SSO/src/window_fault_types.json")
    ap.add_argument("--sections", default="RAW,IND,LOFO")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--n-fit", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = set(a.sections.split(",")); t0 = time.time()
    runs = [load_run(d) for d in a.runs]
    meta = runs[0][0]; nc, img, total = int(meta["nc"]), int(meta["img"]), float(meta["total_gflops"])
    cum = meta["cum_gflops"]; C = {int(k): v for k, v in meta["channels"].items()}
    HW = {int(k): v for k, v in meta["hw"].items()}; layers = [int(v) for v in meta["layers"]]
    R = dict(runs=a.runs, b=B, delta=DELTA, device=dev)

    def cost_int(Lx, px, rel, dim, hidden=64):
        h = head_gflops(dim, C[Lx], HW[Lx], "band_avgmax" if px in ("band_avgmax",) else px, hidden)
        return np.where(rel, (cum[Lx] + h) / total, (total + h) / total)

    # ---------------- RAW: localisation metrics of the learned raw-signal gates
    if "RAW" in S:
        dec = json.load(open(a.released)); RAWR = {}
        for gate in ("cnn", "gb"):
            ev, pr = [], []
            for ri, (m, r) in enumerate(runs):
                t_ = r["test"]; ids = list(t_["ids"])
                for seed, rel_ids in dec[gate].items():
                    s = set(rel_ids); assert s <= set(ids), "released ids not found in the cached test split"
                    rel = np.array([i in s for i in ids])
                    ev.append(evaluate(t_, nc, img, rel, np.where(rel, 0.0, 1.0)))
                    pr.append(paired(t_, rel, nc, img))
                    print(f"RAW {gate} run {ri} seed {seed}: mAP@0.5 {ev[-1]['map50']:.4f}  "
                          f"r_c {ev[-1]['release_clean']:.3f}  r_f {ev[-1]['release_faulty']:.4f}  "
                          f"TP lost {sum(pr[-1]['tp_removed']):.0f}", flush=True)
            RAWR[gate] = dict(agg(ev), paired=mean_dicts(pr))
        RAWR["full"] = agg([evaluate(r["test"], nc, img, np.zeros(len(r["test"]["y"]), bool),
                                     np.ones(len(r["test"]["y"]))) for m, r in runs])
        R["RAW"] = RAWR

    # ---------------- IND: fit / select on the training split, calibrate on the untouched validation split
    if "IND" in S:
        rows = {}                                   # (L, pool) -> list of per run x seed records
        cache = {}
        for ri, (m, r) in enumerate(runs):
            ytr = r["train"]["y"].astype(int); rs = np.random.RandomState(3000)
            sel = np.zeros(len(ytr), bool)
            n_sel = len(ytr) - a.n_fit
            for cls in (0, 1):
                idx = np.where(ytr == cls)[0]; rs.shuffle(idx)
                sel[idx[: int(round(n_sel * len(idx) / len(ytr)))]] = True
            for Lx in layers:
                for px in POOLS:
                    Xtr, Xva, Xte = (pool2(r[s], Lx, px) for s in ("train", "val", "test"))
                    for hs in range(a.head_seeds):
                        net, mu, sd = train_gate(Xtr[~sel], ytr[~sel], Xtr[sel], ytr[sel], hs, dev=dev)
                        ps = predict(net, mu, sd, Xtr[sel], dev); pv = predict(net, mu, sd, Xva, dev)
                        pt = predict(net, mu, sd, Xte, dev)
                        t_sel = np_threshold(ps, ytr[sel], B); rs_ = ps < t_sel
                        rows.setdefault((Lx, px), []).append(dict(
                            auroc_sel=auroc(ytr[sel], ps),
                            saving_sel=float(1 - cost_int(Lx, px, rs_, Xte.shape[1]).mean())))
                        cache[(ri, hs, Lx, px)] = (pv, pt, Xte.shape[1])
            print(f"IND run {ri}: {len(ytr) - sel.sum()} fitting, {sel.sum()} selection windows "
                  f"({int(ytr[sel].sum())} faulty), {time.time() - t0:.0f}s", flush=True)
        best_pool = {Lx: max(POOLS, key=lambda px: np.mean([d["auroc_sel"] for d in rows[(Lx, px)]])) for Lx in layers}
        best_L = max(layers, key=lambda Lx: np.mean([d["saving_sel"] for d in rows[(Lx, best_pool[Lx])]]))
        px = best_pool[best_L]
        emp, umb = [], []
        for ri, (m, r) in enumerate(runs):
            t_ = r["test"]; y = t_["y"].astype(bool); yv = r["val"]["y"].astype(int); nf = int(yv.sum())
            for hs in range(a.head_seeds):
                pv, pt, dim = cache[(ri, hs, best_L, px)]
                t = np_threshold(pv, yv, B); rel = pt < t
                e = evaluate(t_, nc, img, rel, cost_int(best_L, px, rel, dim)); e["released_faulty_n"] = int(rel[y].sum())
                e["auroc_test"] = auroc(y, pt); emp.append(e)
                ku = umbrella_k(nf, B, DELTA); tu = thr_k(pv, yv, ku); relu = pt < tu
                eu = evaluate(t_, nc, img, relu, cost_int(best_L, px, relu, dim)); eu["k"] = ku
                eu["released_faulty_n"] = int(relu[y].sum()); umb.append(eu)
        R["IND"] = dict(n_fit=a.n_fit, chosen_layer=best_L, chosen_pool=px,
                        selection={f"{Lx}|{p}": {k: float(np.mean([d[k] for d in v])) for k in v[0]}
                                   for (Lx, p), v in rows.items()},
                        empirical=agg(emp), umbrella=agg(umb))
        print(f"IND chosen layer {best_L} pool {px}: empirical r_c {R['IND']['empirical']['release_clean']['mean']:.3f} "
              f"r_f {R['IND']['empirical']['release_faulty']['mean']:.4f}; umbrella k "
              f"{R['IND']['umbrella']['k']['mean']:.0f} r_c {R['IND']['umbrella']['release_clean']['mean']:.3f} "
              f"r_f {R['IND']['umbrella']['release_faulty']['mean']:.4f}", flush=True)

    # ---------------- LOFO: band gate trained without one fault type
    if "LOFO" in S:
        ft = {k: set(v) for k, v in json.load(open(a.types)).items()}
        Lx, px = 21, "band_avgmax"; LO = {}
        for t in ["none"] + TYPES:
            recs = []
            for ri, (m, r) in enumerate(runs):
                ty = {s: [ft.get(i, set()) for i in r[s]["ids"]] for s in ("train", "val", "test")}
                keep = {s: np.array([(len(v) == 0) or (t not in v) for v in ty[s]]) for s in ("train", "val")}
                for s in ("train", "val"):
                    yy = np.array([len(v) > 0 for v in ty[s]]); assert (yy == r[s]["y"].astype(bool)).all(), "type map mismatch"
                te = ty["test"]
                masks = dict(clean=np.array([len(v) == 0 for v in te]))
                for tt in TYPES:
                    masks[f"pure_{tt}"] = np.array([len(v) > 0 and v == {tt} for v in te])
                if t != "none":
                    masks["any_held"] = np.array([t in v for v in te])
                    masks["seen"] = np.array([len(v) > 0 and t not in v for v in te])
                Xtr, Xva, Xte = (pool2(r[s], Lx, px) for s in ("train", "val", "test"))
                ytr, yva = r["train"]["y"].astype(int), r["val"]["y"].astype(int)
                for hs in range(a.head_seeds):
                    kt, kv = keep["train"], keep["val"]
                    net, mu, sd = train_gate(Xtr[kt], ytr[kt], Xva[kv], yva[kv], hs, dev=dev)
                    pv, pt = predict(net, mu, sd, Xva[kv], dev), predict(net, mu, sd, Xte, dev)
                    rel = pt < np_threshold(pv, yva[kv], B)
                    recs.append({k: float(rel[mk].mean()) for k, mk in masks.items()})
            LO[t] = dict({k: {"mean": float(np.mean([d[k] for d in recs])), "sd": float(np.std([d[k] for d in recs], ddof=1))}
                          for k in recs[0]}, n={k: int(v.sum()) for k, v in masks.items()})
            print(f"LOFO held out {t}: " + "  ".join(f"{k} {v['mean']:.4f}" for k, v in LO[t].items() if k != "n"), flush=True)
        R["LOFO"] = LO

    R["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
