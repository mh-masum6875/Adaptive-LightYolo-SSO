"""Train the clean-window gates on cached features and evaluate
every policy, budget, baseline, prevalence level, node and corruption.

Inputs are the folders written by extract_features.py (one per detector training seed).
Nothing here touches the detector weights, so localisation of every window that
is NOT released is identical to the full detector by construction.

Run from the LightYolo-SSO root (CPU is fine, GPU is used if present):
  python Adaptive-LightYolo-SSO/src/backbone_gate.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
     --corruptions drop10,drop20,miss0,miss1,miss2,miss3 \
     --nodes rebuild-v2/data/benchmarks/base_windows.npz \
     --cascade gate_cache/cascade_loc_hard --out gate_results/loc_hard
Outputs: <out>.json (all numbers) and <out>.txt (readable summary).
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import map_from, auroc, np_threshold

POOLS = ["gap", "gmp", "band_avg", "band_max", "band_avgmax", "band_time"]
BUDGETS = [0.005, 0.01, 0.02, 0.05]
HEADLINE_B = 0.01
PREV = [0.45, 0.30, 0.20, 0.10, 0.05, 0.01]
HIDDEN = 64


# ----------------------------------------------------------------- data
def load_run(d, splits=("train", "val", "test")):
    meta = json.load(open(os.path.join(d, "meta.json")))
    meta["cum_gflops"] = [float(v) for v in meta["cum_gflops"]]
    recs = {}
    for s in splits:
        p = os.path.join(d, f"{s}.pkl")
        if os.path.exists(p):
            recs[s] = pickle.load(open(p, "rb"))
    return meta, recs


def pooled(rec, L, pool):
    f = rec["feats"][L] if L in rec["feats"] else rec["feats"][str(L)]
    bm, bx, bt = (f["bm"].astype(np.float32), f["bx"].astype(np.float32), f["bt"].astype(np.float32))
    n = bm.shape[0]
    if pool == "gap":
        return bm.mean(2)
    if pool == "gmp":
        return bx.max(2)
    if pool == "band_avg":
        return bm.reshape(n, -1)
    if pool == "band_max":
        return bx.reshape(n, -1)
    if pool == "band_avgmax":
        return np.concatenate([bm.reshape(n, -1), bx.reshape(n, -1)], 1)
    if pool == "band_time":
        return bt.reshape(n, -1)
    raise ValueError(pool)


# ----------------------------------------------------------------- gate head
class Head(nn.Module):
    """Same template as the NCAA version's exit branch: FC -> ReLU -> Dropout -> FC."""
    def __init__(self, d, h=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


def head_params(d, h=HIDDEN):
    return d * h + h + h + 1


def head_gflops(d, C, hw, pool, h=HIDDEN):
    pool_ops = C * hw[0] * hw[1] * (2 if pool in ("band_avgmax",) else 1)
    return (2.0 * (d * h + h) + pool_ops) / 1e9


def train_head(Xtr, ytr, Xva, yva, seed, epochs=40, dev="cpu", select=True):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=dev)
    va = torch.tensor((Xva - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    net = Head(tr.shape[1]).to(dev)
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
        if not select:                      # fixed number of epochs (out-of-fold calibration)
            continue
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(va)).cpu().numpy()
        a = auroc(yva, pv)
        if a > best:
            best = a; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if select:
        net.load_state_dict(best_state)
    net.eval()
    return net, mu, sd


def predict(net, mu, sd, X, dev="cpu"):
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev))).cpu().numpy()


# ----------------------------------------------------------------- evaluation
def evaluate(test, nc, img, release, cost, alarm=None):
    """release: bool array, released windows return no boxes.
    alarm: bool array of windows that exit as a window-level alarm (no boxes either).
    cost: per-window cost as a fraction of the full detector."""
    drop = release | (alarm if alarm is not None else False)
    preds = [np.zeros((0, 6), np.float32) if d else p for p, d in zip(test["dets"], drop)]
    m = map_from(preds, test["labels"], img, nc)
    y = test["y"].astype(bool)
    lost = np.zeros(nc); tot = np.zeros(nc)
    for lab, d in zip(test["labels"], drop):
        for c in lab[:, 0].astype(int):
            tot[c] += 1
            if d:
                lost[c] += 1
    return dict(map50=m["map50"], map=m["map"], ap50_per_class=m["ap50_per_class"],
                release_clean=float(release[~y].mean()) if (~y).any() else float("nan"),
                release_faulty=float(release[y].mean()) if y.any() else float("nan"),
                alarm_rate=float(alarm.mean()) if alarm is not None else 0.0,
                lost_boxes_per_class=[float(l / t) if t else 0.0 for l, t in zip(lost, tot)],
                cost=float(np.mean(cost)), saving=float(1 - np.mean(cost)))


def agg(dicts):
    """mean and sd of every numeric field over a list of result dicts."""
    out = {}
    for k in dicts[0]:
        v = [d[k] for d in dicts]
        if isinstance(v[0], (int, float)):
            a = np.array(v, float)
            out[k] = {"mean": float(np.nanmean(a)), "sd": float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0, "n": len(a)}
        elif isinstance(v[0], list) and v[0] and isinstance(v[0][0], (int, float)):
            a = np.array(v, float)
            out[k] = {"mean": a.mean(0).tolist(), "sd": (a.std(0, ddof=1) if len(a) > 1 else 0 * a[0]).tolist()}
        else:
            out[k] = v[0]
    return out


def prevalence_saving(rc, rf, cE, cF, p):
    return 1.0 - ((1 - p) * (rc * cE + (1 - rc) * cF) + p * (rf * cE + (1 - rf) * cF))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--corruptions", default="")
    ap.add_argument("--nodes", default="", help="base_windows.npz with the node id of every window")
    ap.add_argument("--cascade", default="", help="folder written by external_cascade.py")
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--layers", default="")
    ap.add_argument("--calib", choices=("val", "oof"), default="val",
                    help="val: threshold on the validation split (default). oof: for small benchmarks, merge train and "
                         "val, score every window out-of-fold (--folds), set the threshold on those scores, and train the "
                         "final gate on all of train+val for a fixed 40 epochs")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    runs = [load_run(d) for d in a.runs]
    meta = runs[0][0]
    nc, img, total = int(meta["nc"]), int(meta["img"]), float(meta["total_gflops"])
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [int(v) for v in meta["layers"]]
    cum = meta["cum_gflops"]
    C = {int(k): v for k, v in meta["channels"].items()}
    HW = {int(k): v for k, v in meta["hw"].items()}
    R = dict(dataset=os.path.basename(a.out), runs=a.runs, img=img, nc=nc, params=meta["params"],
             total_gflops=total, exit_share={L: cum[L] / total for L in layers}, channels=C, hw=HW)

    # -------- full detector (no gating), per run: the reference and a check against test.py
    full = []
    for m, r in runs:
        t = r["test"]
        full.append(evaluate(t, nc, img, np.zeros(len(t["y"]), bool), np.ones(len(t["y"]))))
    R["full"] = agg(full)
    R["test_windows"] = int(len(runs[0][1]["test"]["y"])); R["test_faulty"] = int(runs[0][1]["test"]["y"].sum())
    R["val_windows"] = int(len(runs[0][1]["val"]["y"])); R["n_faulty_val"] = int(runs[0][1]["val"]["y"].sum())
    print(f"full detector test mAP@0.5 per run: {[round(f['map50'], 4) for f in full]}", flush=True)

    # -------- gate training: every layer x pooling x head seed x run
    P = {}            # (run_i, L, pool, hs) -> dict(val=..., test=..., net state)
    auc = {}
    for L in layers:
        for pool in POOLS:
            rows = []
            for ri, (m, r) in enumerate(runs):
                Xtr, Xva, Xte = (pooled(r[s], L, pool) for s in ("train", "val", "test"))
                for hs in range(a.head_seeds):
                    if a.calib == "oof":
                        XD = np.concatenate([Xtr, Xva]); yD = np.concatenate([r["train"]["y"], r["val"]["y"]])
                        rs = np.random.RandomState(1000 + hs); fold = np.zeros(len(yD), int)
                        for cls in (0, 1):                                   # stratified folds
                            idx = np.where(yD == cls)[0]; rs.shuffle(idx); fold[idx] = np.arange(len(idx)) % a.folds
                        pv = np.zeros(len(yD))
                        for k in range(a.folds):
                            tr_, ho = fold != k, fold == k
                            nk, mk, sk = train_head(XD[tr_], yD[tr_], XD[ho], yD[ho], seed=hs, dev=dev, select=False)
                            pv[ho] = predict(nk, mk, sk, XD[ho], dev)
                        net, mu, sd = train_head(XD, yD, XD, yD, seed=hs, dev=dev, select=False)
                        pt = predict(net, mu, sd, Xte, dev); yv_ = yD
                    else:
                        net, mu, sd = train_head(Xtr, r["train"]["y"], Xva, r["val"]["y"], seed=hs, dev=dev)
                        pv, pt = predict(net, mu, sd, Xva, dev), predict(net, mu, sd, Xte, dev); yv_ = r["val"]["y"]
                    P[(ri, L, pool, hs)] = dict(val=pv, test=pt, net=net, mu=mu, sd=sd)
                    rows.append(dict(val=auroc(yv_, pv), test=auroc(r["test"]["y"], pt)))
            d = Xtr.shape[1]
            auc[(L, pool)] = dict(val_mean=float(np.mean([x["val"] for x in rows])),
                                  val_sd=float(np.std([x["val"] for x in rows], ddof=1)),
                                  test_mean=float(np.mean([x["test"] for x in rows])),
                                  test_sd=float(np.std([x["test"] for x in rows], ddof=1)),
                                  dim=int(d), head_params=head_params(d),
                                  head_gflops=head_gflops(d, C[L], HW[L], pool))
            print(f"layer {L:>2} {pool:<11} dim {d:>5}  AUROC val {auc[(L, pool)]['val_mean']:.4f} "
                  f"test {auc[(L, pool)]['test_mean']:.4f} +- {auc[(L, pool)]['test_sd']:.4f}", flush=True)
    R["gate_auroc"] = {f"{L}|{p}": v for (L, p), v in auc.items()}
    R["calibration"] = a.calib if a.calib == "val" else f"oof{a.folds}"
    if a.calib == "oof":    # from here on, "val" scores are the out-of-fold scores over train+val
        for m, r in runs:
            r["val"] = dict(y=np.concatenate([r["train"]["y"], r["val"]["y"]]))
        R["n_faulty_val"] = int(runs[0][1]["val"]["y"].sum()); R["val_windows"] = int(len(runs[0][1]["val"]["y"]))
    best_pool = {L: max(POOLS, key=lambda p: auc[(L, p)]["val_mean"]) for L in layers}
    R["best_pool_per_layer"] = best_pool

    def cost_release(L, pool, release, extra_heads=0.0):
        h = auc[(L, pool)]["head_gflops"] + extra_heads
        return np.where(release, (cum[L] + h) / total, (total + h) / total)

    # -------- budgets per layer (best pooling), choose the operating exit by VALIDATION cost
    def run_budget(L, pool, b):
        res = []
        for ri, (m, r) in enumerate(runs):
            for hs in range(a.head_seeds):
                q = P[(ri, L, pool, hs)]
                t = np_threshold(q["val"], r["val"]["y"], b)
                rel = q["test"] < t
                e = evaluate(r["test"], nc, img, rel, cost_release(L, pool, rel))
                rv = q["val"] < t
                e["val_saving"] = float(1 - np.mean(cost_release(L, pool, rv)))
                e["threshold"] = float(t)
                res.append(e)
        return res
    per_layer = {}
    for L in layers:
        per_layer[L] = {str(b): agg(run_budget(L, best_pool[L], b)) for b in BUDGETS}
    R["per_layer"] = {str(L): v for L, v in per_layer.items()}
    best_L = max(layers, key=lambda L: per_layer[L][str(HEADLINE_B)]["val_saving"]["mean"])
    bp = best_pool[best_L]
    R["chosen"] = dict(layer=best_L, pool=bp, budget=HEADLINE_B,
                       rule="exit layer with the highest validation saving at the headline budget; pooling with the highest validation AUROC at that layer")
    print(f"\nchosen exit: layer {best_L}, pooling {bp} (by validation)", flush=True)

    # -------- policies at the headline budget, chosen exit
    pol = {}
    pol["proposed_np_clean_only"] = per_layer[best_L][str(HEADLINE_B)]
    res_fixed, res_sym, res_oracle, res_two = [], [], [], []
    for ri, (m, r) in enumerate(runs):
        t_ = r["test"]; y = t_["y"].astype(bool)
        for hs in range(a.head_seeds):
            q = P[(ri, best_L, bp, hs)]
            rel = q["test"] < 0.10                                     # fixed confidence 0.90 on "clean"
            res_fixed.append(evaluate(t_, nc, img, rel, cost_release(best_L, bp, rel)))
            rel = q["test"] <= 0.10; alarm = q["test"] >= 0.90         # symmetric exit (NCAA policy)
            res_sym.append(evaluate(t_, nc, img, rel, cost_release(best_L, bp, rel | alarm), alarm=alarm))
        rel = ~y                                                         # oracle gate at the chosen exit
        res_oracle.append(evaluate(t_, nc, img, rel, cost_release(best_L, bp, rel)))
    pol["fixed_threshold_0.90"] = agg(res_fixed)
    pol["symmetric_exit_0.90"] = agg(res_sym)
    pol["oracle_gate"] = agg(res_oracle)

    # two exits: release at La if p_a < t_a, else at Lb if p_b < t_b; thresholds on validation
    pairs = [(x, z) for x in layers for z in layers if x < z]
    best_pair, best_pair_val, pair_res = None, -1, {}
    for La, Lb in pairs:
        pa_, pb_ = best_pool[La], best_pool[Lb]
        res, vsav = [], []
        for ri, (m, r) in enumerate(runs):
            yv = r["val"]["y"].astype(bool); nf = int(yv.sum()); kmax = int(np.floor(HEADLINE_B * nf))
            for hs in range(a.head_seeds):
                qa, qb = P[(ri, La, pa_, hs)], P[(ri, Lb, pb_, hs)]
                ha, hb = auc[(La, pa_)]["head_gflops"], auc[(Lb, pb_)]["head_gflops"]
                sa = np.sort(qa["val"][yv]); best = None
                for ka in range(0, kmax + 1):
                    ta = float(sa[ka]) if ka < len(sa) else float("inf")
                    ra = qa["val"] < ta
                    left = kmax - int((ra & yv).sum())
                    if left < 0:
                        continue
                    sb = np.sort(qb["val"][yv & ~ra])
                    tb = float(sb[left]) if left < len(sb) else float("inf")
                    rb = (~ra) & (qb["val"] < tb)
                    c = np.where(ra, (cum[La] + ha) / total,
                                 np.where(rb, (cum[Lb] + ha + hb) / total, (total + ha + hb) / total))
                    if best is None or c.mean() < best[0]:
                        best = (c.mean(), ta, tb)
                _, ta, tb = best
                ra = qa["test"] < ta; rb = (~ra) & (qb["test"] < tb)
                c = np.where(ra, (cum[La] + ha) / total,
                             np.where(rb, (cum[Lb] + ha + hb) / total, (total + ha + hb) / total))
                e = evaluate(r["test"], nc, img, ra | rb, c)
                e["share_at_first_exit"] = float(ra.mean()); e["val_saving"] = float(1 - best[0])
                res.append(e)
        pair_res[f"{La}->{Lb}"] = agg(res)
        if pair_res[f"{La}->{Lb}"]["val_saving"]["mean"] > best_pair_val:
            best_pair_val = pair_res[f"{La}->{Lb}"]["val_saving"]["mean"]; best_pair = f"{La}->{Lb}"
    R["two_exit"] = pair_res
    if best_pair is not None:
        pol["two_exits_" + best_pair] = pair_res[best_pair]

    # external cascade (MobileNetV3-Small window classifier in front of the full detector)
    casc_rates, cg = [], None
    if a.cascade and os.path.exists(os.path.join(a.cascade, "scores.npz")):
        z = np.load(os.path.join(a.cascade, "scores.npz"), allow_pickle=True)
        cmeta = json.load(open(os.path.join(a.cascade, "meta.json")))
        cg = float(cmeta["gflops"])
        res = []
        for ri, (m, r) in enumerate(runs):
            for cs in range(int(cmeta["seeds"])):
                vmap = dict(zip(z[f"val_ids_s{cs}"], z[f"val_p_s{cs}"]))
                tmap = dict(zip(z[f"test_ids_s{cs}"], z[f"test_p_s{cs}"]))
                pv = np.array([vmap[i] for i in r["val"]["ids"]]); pt = np.array([tmap[i] for i in r["test"]["ids"]])
                t = np_threshold(pv, r["val"]["y"], HEADLINE_B)
                rel = pt < t
                c = np.where(rel, cg / total, (cg + total) / total)
                e = evaluate(r["test"], nc, img, rel, c); e["gate_auroc"] = auroc(r["test"]["y"], pt)
                y_ = r["test"]["y"].astype(bool)
                casc_rates.append((float(rel[~y_].mean()), float(rel[y_].mean())))
                res.append(e)
        pol["cascade_mobilenetv3s"] = agg(res)
        R["cascade_gflops"] = cg; R["cascade_params"] = cmeta.get("params")
    R["policies"] = pol

    # -------- prevalence: expected saving from measured release rates
    def prev_curve(L, pool, b, oracle=False, cascade=None):
        out = {str(p): [] for p in PREV}
        h = auc[(L, pool)]["head_gflops"]
        for ri, (m, r) in enumerate(runs):
            y = r["test"]["y"].astype(bool)
            for hs in range(a.head_seeds):
                if oracle:
                    rc, rf = 1.0, 0.0
                else:
                    q = P[(ri, L, pool, hs)]; t = np_threshold(q["val"], r["val"]["y"], b)
                    rel = q["test"] < t; rc, rf = rel[~y].mean(), rel[y].mean()
                for p in PREV:
                    out[str(p)].append(prevalence_saving(rc, rf, (cum[L] + h) / total, (total + h) / total, p))
        return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in out.items()}
    R["prevalence"] = {"proposed": prev_curve(best_L, bp, HEADLINE_B),
                       "oracle": prev_curve(best_L, bp, HEADLINE_B, oracle=True)}
    for L in layers:
        R["prevalence"][f"layer_{L}"] = prev_curve(L, best_pool[L], HEADLINE_B)
    if casc_rates:
        R["prevalence"]["cascade"] = {str(p): {"mean": float(np.mean([prevalence_saving(rc, rf, cg / total, (cg + total) / total, p) for rc, rf in casc_rates])),
                                               "sd": float(np.std([prevalence_saving(rc, rf, cg / total, (cg + total) / total, p) for rc, rf in casc_rates], ddof=1))}
                                      for p in PREV}

    # -------- per fault type and per node (chosen exit, headline budget)
    if a.nodes and os.path.exists(a.nodes):
        nodes = np.load(a.nodes)["nodes"]
        per = {}
        for ri, (m, r) in enumerate(runs):
            ids = r["test"]["ids"]; y = r["test"]["y"].astype(bool)
            nid = np.array([int(nodes[int(i[1:])]) for i in ids])
            for hs in range(a.head_seeds):
                q = P[(ri, best_L, bp, hs)]; t = np_threshold(q["val"], r["val"]["y"], HEADLINE_B)
                rel = q["test"] < t
                for n in np.unique(nid):
                    k = nid == n
                    d = per.setdefault(int(n), dict(n_clean=int((k & ~y).sum()), n_faulty=int((k & y).sum()), rc=[], rf=[]))
                    if (k & ~y).any(): d["rc"].append(float(rel[k & ~y].mean()))
                    if (k & y).any(): d["rf"].append(float(rel[k & y].mean()))
        rows = {n: dict(n_clean=v["n_clean"], n_faulty=v["n_faulty"],
                        release_clean=float(np.mean(v["rc"])) if v["rc"] else None,
                        release_faulty=float(np.mean(v["rf"])) if v["rf"] else None) for n, v in per.items()}
        big = [v["release_clean"] for v in rows.values() if v["n_clean"] >= 10 and v["release_clean"] is not None]
        R["per_node"] = dict(nodes=rows, n_nodes=len(rows), n_nodes_ge10=len(big),
                             release_clean_min=float(np.min(big)) if big else None,
                             release_clean_median=float(np.median(big)) if big else None,
                             release_clean_max=float(np.max(big)) if big else None,
                             nodes_with_any_faulty_release=int(sum(1 for v in rows.values() if (v["release_faulty"] or 0) > 0)))

    # -------- corruptions: thresholds and heads from CLEAN data, applied to corrupted test windows
    if a.corruptions:
        cor = {}
        for kind in a.corruptions.split(","):
            fres, gres = [], []
            for ri, run_dir in enumerate(a.runs):
                d = f"{run_dir}_{kind}"
                if not os.path.exists(os.path.join(d, "test.pkl")):
                    continue
                _, rc_ = load_run(d, splits=("test",))
                t_ = rc_["test"]; m, r = runs[ri]
                fres.append(evaluate(t_, nc, img, np.zeros(len(t_["y"]), bool), np.ones(len(t_["y"]))))
                for hs in range(a.head_seeds):
                    q = P[(ri, best_L, bp, hs)]; t = np_threshold(q["val"], r["val"]["y"], HEADLINE_B)
                    pt = predict(q["net"], q["mu"], q["sd"], pooled(t_, best_L, bp), dev)
                    rel = pt < t
                    e = evaluate(t_, nc, img, rel, cost_release(best_L, bp, rel)); e["gate_auroc"] = auroc(t_["y"], pt)
                    gres.append(e)
            if fres:
                cor[kind] = dict(full=agg(fres), gated=agg(gres))
                print(f"corruption {kind}: full mAP@0.5 {cor[kind]['full']['map50']['mean']:.4f}, gated "
                      f"{cor[kind]['gated']['map50']['mean']:.4f}, release clean "
                      f"{cor[kind]['gated']['release_clean']['mean']:.3f}, faulty {cor[kind]['gated']['release_faulty']['mean']:.4f}")
        R["corruption"] = cor

    # -------- save gate configuration for ONNX export (run 0, head seed 0, chosen exit)
    q = P[(0, best_L, bp, 0)]; t = np_threshold(q["val"], runs[0][1]["val"]["y"], HEADLINE_B)
    torch.save(dict(state=q["net"].state_dict(), mu=q["mu"], sd=q["sd"], layer=best_L, pool=bp,
                    bands=int(meta["bands"]), threshold=float(t), hidden=HIDDEN, img=img,
                    weights=meta["weights"]), a.out + "_gate.pt")
    R["export_threshold"] = float(t)
    R["runtime_s"] = round(time.time() - t_start, 1)
    with open(a.out + ".json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    write_summary(R, a.out + ".txt")
    print("saved", a.out + ".json", a.out + ".txt", a.out + "_gate.pt")


def ms(d, k, scale=1.0, nd=3):
    v = d[k]
    return f"{scale * v['mean']:.{nd}f} +- {scale * v['sd']:.{nd}f}"


def write_summary(R, path):
    L = []
    w = L.append
    w(f"GATE RESULTS  {R['dataset']}   test windows {R['test_windows']} ({R['test_faulty']} faulty)")
    w(f"detector: {R['params']:,} params, {R['total_gflops']:.3f} GFLOPs at {R['img']} px")
    w(f"full detector mAP@0.5 {ms(R['full'], 'map50', nd=4)}   mAP@0.5:0.95 {ms(R['full'], 'map', nd=4)}")
    w("")
    w("GATE AUROC (test, mean +- sd over detector seeds x head seeds)")
    for k, v in R["gate_auroc"].items():
        w(f"  layer {k:<16} dim {v['dim']:>5}  params {v['head_params']:>7,}  val {v['val_mean']:.4f}  test {v['test_mean']:.4f} +- {v['test_sd']:.4f}")
    w("")
    w(f"CHOSEN EXIT: layer {R['chosen']['layer']}, pooling {R['chosen']['pool']}, budget {R['chosen']['budget']}")
    w("")
    w("PER LAYER (best pooling) x BUDGET:  release clean | release faulty | mAP@0.5 | saving")
    for Ls, bd in R["per_layer"].items():
        for b, v in bd.items():
            w(f"  L{Ls:<3} b={b:<6} {ms(v, 'release_clean')} | {ms(v, 'release_faulty', nd=4)} | {ms(v, 'map50', nd=4)} | {ms(v, 'saving')}")
    w("")
    w("POLICIES (headline budget)")
    for k, v in R["policies"].items():
        w(f"  {k:<28} release clean {ms(v, 'release_clean')}  faulty {ms(v, 'release_faulty', nd=4)}  "
          f"mAP@0.5 {ms(v, 'map50', nd=4)}  saving {ms(v, 'saving')}")
    w("")
    w("PREVALENCE (FLOP saving vs share of faulty windows)")
    for k, v in R["prevalence"].items():
        w("  " + k.ljust(10) + "  ".join(f"{p}:{v[p]['mean']:.3f}" for p in v))
    if "per_node" in R:
        n = R["per_node"]
        w("")
        w(f"PER NODE: {n['n_nodes']} nodes, {n['n_nodes_ge10']} with >=10 clean test windows; clean release "
          f"min {n['release_clean_min']:.3f}, median {n['release_clean_median']:.3f}, max {n['release_clean_max']:.3f}; "
          f"nodes with any released faulty window: {n['nodes_with_any_faulty_release']}")
    if R.get("corruption"):
        w("")
        w("CORRUPTIONS (gate and threshold from clean data)")
        for k, v in R["corruption"].items():
            w(f"  {k:<7} full mAP@0.5 {ms(v['full'], 'map50', nd=4)} | gated {ms(v['gated'], 'map50', nd=4)} | "
              f"release clean {ms(v['gated'], 'release_clean')} faulty {ms(v['gated'], 'release_faulty', nd=4)}")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
