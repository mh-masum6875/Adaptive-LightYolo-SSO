"""Held-out calibration: analysis of heldout_scores.py's scores together with the raw-signal gates' scores
(raw_gate/raw_scores.py, one scikit-learn version for every gradient-boosting number).

  VAL     thresholds from the validation split (k = floor(b n_f), b = 1%) for every gate, evaluated on the test split:
          release rates, compute saving at 45%, 10%, 1% faulty windows, mAP@0.5, full-detector true positives lost
  HALF    thresholds from windows that took no part in training or choosing anything: the test split is cut into two
          stratified halves 200 times; one half sets the threshold (empirical k = floor(b n_f) and umbrella k), the
          other half is used only for evaluation. The same 200 cuts are used for every gate, so differences are paired.
  CURVE   the same held-out protocol at b = 0.5%, 1%, 2%, 5%
  TWO     two-stage exit (gradient boosting, then the band gate) under VAL and HALF
  LOSS    fault instances in released faulty windows by type, duration, and intensity (VAL, band gate)

  python src/heldout_calibration.py --scores heldout_scores.pkl.gz --raw raw_scores.npz --manifest manifest.csv \
      --out results/heldout_calibration.json
"""
from __future__ import annotations
import argparse, csv, gzip, json, os, pickle, sys, time
import numpy as np
if not hasattr(np, "trapz"):          # NumPy 2 renamed it; same integral as yolov7 expects
    np.trapz = np.trapezoid

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import auroc, map_from
from gate_controls import umbrella_k, window_matches
from backbone_gate import head_gflops

B, DELTA, PIS = 0.01, 0.05, (0.45, 0.10, 0.01)
C_GB = 2.4e-5                       # gradient-boosting gate: ~2,400 comparisons + ~12,000 arithmetic ops, share of F
F_DET = 0.6202368e9                 # detector FLOPs (thop, 640 px)
CNN_FLOPS = None                    # filled from raw_scores.npz


def kth(s, k):
    s = np.sort(s)
    return -np.inf if k < 0 else (float(s[k]) if k < len(s) else np.inf)


def saving(cost, y, pis=PIS):
    return {str(p): float(1 - ((1 - p) * cost[~y].mean() + p * cost[y].mean())) for p in pis}


def joint(s1, s2, y, k, cL, cF, c1=C_GB, pi=0.45):
    """two-stage thresholds sharing one budget k on (s1, s2, y): the split that minimises the expected cost at pi"""
    best = None
    for k1 in range(-1, k + 1):
        t1 = kth(s1[y], k1); r1 = s1 < t1
        k2 = k - int((r1 & y).sum())
        if k2 < 0:
            continue
        t2 = kth(s2[~r1 & y], k2); r2 = ~r1 & (s2 < t2)
        cost = np.where(r1, c1, np.where(r2, c1 + cL, c1 + cF))
        c = (1 - pi) * cost[~y].mean() + pi * cost[y].mean()
        if best is None or c < best[0]:
            best = (c, t1, t2, k1)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw-learned", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw_gate_summary.json"))
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--map-splits", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    R = pickle.load(gzip.open(a.scores))
    Z = np.load(a.raw)
    runs = R["runs"]; r0 = runs[0]
    ids = list(r0["test_ids"]); assert all(list(r["test_ids"]) == ids for r in runs)
    assert list(Z["test_ids"]) == ids and list(Z["val_ids"]) == list(r0["val_ids"])
    yt = r0["test_y"].astype(bool); yv = r0["val_y"].astype(bool)
    cum, tot = r0["cum_gflops"], r0["total_gflops"]
    C21, HW21 = int(r0["channels"]["21"]), r0["hw"]["21"]
    head = lambda dim, h: head_gflops(dim, C21, HW21, "band_avgmax", h)          # as in gate_controls.py
    cL = {"band": (cum[21] + head(512, 64)) / tot, "global": (cum[21] + head(128, 256)) / tot}
    cF = {"band": (tot + head(512, 64)) / tot, "global": (tot + head(128, 256)) / tot}
    cnn_share = float(json.load(open(a.raw_learned))["cnn"]["cost_share"])
    nc, img = int(r0["nc"]), int(r0["img"])

    # ---------------------------------------------------------------- gate definitions: (val, test) per instance
    G = {}
    for name, key in (("band", "band_avgmax_h64"), ("global", "gap_gmp_h256"), ("shift0", "shift0_h64"),
                      ("shift3", "shift3_h64"), ("shift5", "shift5_h64")):
        G[name] = [(ri, run["scores"][f"{key}|{hs}"]) for ri, run in enumerate(runs) for hs in range(3)]
    G["gb"] = [(ri, (Z["gb_val"], Z["gb_test"])) for ri in range(len(runs))]
    G["cnn"] = [(ri, (Z[f"cnn{s}_val"], Z[f"cnn{s}_test"])) for ri in range(len(runs)) for s in range(3)]
    kind = {g: ("ext" if g in ("gb", "cnn") else "int") for g in G}
    cext = {"gb": C_GB, "cnn": cnn_share}

    def cost_of(g, rel):
        if kind[g] == "ext":
            return np.where(rel, cext[g], cext[g] + 1.0)
        c = "global" if g == "global" else "band"
        return np.where(rel, cL[c], cF[c])

    # per-window full-detector true positives (conf >= 0.25) and fault boxes, per detector run
    TP = [np.array([window_matches(d, l, img)[0].sum() for d, l in zip(r["test_dets"], r["test_labels"])]) for r in runs]
    NB = np.array([len(l) for l in r0["test_labels"]])
    FP = [np.array([window_matches(d, l, img)[1] for d, l in zip(r["test_dets"], r["test_labels"])]) for r in runs]
    full_map = [map_from(r["test_dets"], r["test_labels"], img, nc)["map50"] for r in runs]
    out = dict(gates=list(G), b=B, delta=DELTA, splits=a.splits, sklearn=str(Z["sklearn"]), torch=str(Z["torch"]),
               full_map50=dict(mean=float(np.mean(full_map)), per_run=full_map),
               auroc_test={g: float(np.mean([auroc(yt, s[1]) for _, s in G[g]])) for g in G})

    def mapg(ri, rel, sub=None):
        r = runs[ri]; idx = np.arange(len(ids)) if sub is None else sub
        preds = [np.zeros((0, 6), np.float32) if rel[i] else r["test_dets"][i] for i in idx]
        return map_from(preds, [r["test_labels"][i] for i in idx], img, nc)["map50"]

    # ---------------------------------------------------------------- VAL
    VAL = {}
    nfv = int(yv.sum()); kv = int(np.floor(B * nfv))
    for g in G:
        rows = []
        for ri, (sv, st) in G[g]:
            t = kth(sv[yv], kv); rel = st < t
            rows.append(dict(rc=float(rel[~yt].mean()), rf=float(rel[yt].mean()), n_rf=int(rel[yt].sum()),
                             saving=saving(cost_of(g, rel), yt), map50=mapg(ri, rel),
                             tp_lost=int(TP[ri][rel].sum()), tp_full=int(TP[ri].sum()), fp_removed=int(FP[ri][rel & ~yt].sum()),
                             boxes_released=int(NB[rel].sum())))
        VAL[g] = rows
        m = lambda k: float(np.mean([r[k] for r in rows]))
        print(f"VAL {g:7s} rc {100*m('rc'):5.1f}%  rf {100*m('rf'):5.2f}%  save45 {100*np.mean([r['saving']['0.45'] for r in rows]):5.1f}  "
              f"mAP {m('map50'):.4f}  TP lost {m('tp_lost'):.2f}", flush=True)
    out["VAL"] = VAL

    # ---------------------------------------------------------------- HALF and CURVE
    rng = np.random.default_rng(2026)
    F_, C_ = np.where(yt)[0], np.where(~yt)[0]
    cuts = []
    for _ in range(a.splits):
        f, c = rng.permutation(F_), rng.permutation(C_)
        cal = np.zeros(len(ids), bool); cal[f[: len(f) // 2]] = True; cal[c[: len(c) // 2]] = True
        cuts.append(cal)
    nfc = int((cuts[0] & yt).sum())
    ks = {"0.005": int(np.floor(0.005 * nfc)), "0.01": int(np.floor(0.01 * nfc)), "0.02": int(np.floor(0.02 * nfc)),
          "0.05": int(np.floor(0.05 * nfc)), "umbrella": umbrella_k(nfc, B, DELTA)}
    HALF = {"n_f_calibration": nfc, "k": ks}
    for g in G:
        res = {kk: dict(rc=[], rf=[], s45=[], s10=[], s01=[], tp_lost=[], exceed=[]) for kk in ks}
        for j, cal in enumerate(cuts):
            ev = ~cal
            for kk, k in ks.items():
                rc, rf, sv_, tl = [], [], [], []
                for ri, (sv, st) in G[g]:
                    t = kth(st[cal & yt], k); rel = st < t
                    rc.append(rel[ev & ~yt].mean()); rf.append(rel[ev & yt].mean())
                    sv_.append(saving(cost_of(g, rel[ev]), yt[ev])); tl.append(TP[ri][rel & ev].sum())
                res[kk]["rc"].append(float(np.mean(rc))); res[kk]["rf"].append(float(np.mean(rf)))
                res[kk]["exceed"].append(float(np.mean(np.array(rf) > (B if kk in ("0.01", "umbrella") else float(kk)))))
                for p, nm in ((0.45, "s45"), (0.1, "s10"), (0.01, "s01")):
                    res[kk][nm].append(float(np.mean([s[str(p)] for s in sv_])))
                res[kk]["tp_lost"].append(float(np.mean(tl)))
        HALF[g] = {kk: {m: (dict(mean=float(np.mean(v)), p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)))
                            if m != "exceed" else float(np.mean(v))) for m, v in d.items()}
                       | {"per_split_rc": d["rc"], "per_split_rf": d["rf"], "per_split_s45": d["s45"], "per_split_s10": d["s10"],
                          "per_split_s01": d["s01"]}
                   for kk, d in res.items()}
        h = HALF[g]["0.01"]; u = HALF[g]["umbrella"]
        print(f"HALF {g:7s} b=1%: rc {100*h['rc']['mean']:5.1f}% [{100*h['rc']['p2_5']:.1f},{100*h['rc']['p97_5']:.1f}]  "
              f"rf {100*h['rf']['mean']:5.2f}%  P(rf>1%) {h['exceed']:.2f}  save45 {100*h['s45']['mean']:5.1f}  "
              f"| umbrella k={ks['umbrella']}: rc {100*u['rc']['mean']:5.1f}%  rf {100*u['rf']['mean']:5.2f}%  P(rf>1%) {u['exceed']:.2f}", flush=True)
    # paired differences in fault-free release (band minus other) over the same cuts
    HALF["paired_rc_band_minus"] = {}
    for g in G:
        if g == "band":
            continue
        d = {}
        for kk in ("0.01", "umbrella"):
            x = np.array(HALF["band"][kk]["per_split_rc"]) - np.array(HALF[g][kk]["per_split_rc"])
            d[kk] = dict(mean=float(x.mean()), p2_5=float(np.percentile(x, 2.5)), p97_5=float(np.percentile(x, 97.5)),
                         share_band_higher=float((x > 0).mean()))
        HALF["paired_rc_band_minus"][g] = d
        print(f"paired band-{g}: b=1% {100*d['0.01']['mean']:+.1f} pts [{100*d['0.01']['p2_5']:+.1f},{100*d['0.01']['p97_5']:+.1f}]"
              f" band higher in {100*d['0.01']['share_band_higher']:.0f}% of cuts; umbrella {100*d['umbrella']['mean']:+.1f} pts", flush=True)
    # mAP on the evaluation halves (first map-splits cuts), band, gb, full detector
    HM = {}
    for g in ("band", "gb", "global", "cnn"):
        vals, fulls = [], []
        for cal in cuts[: a.map_splits]:
            ev = np.where(~cal)[0]
            for ri, (sv, st) in G[g][:: (3 if g in ("band", "global", "cnn") else 1)]:
                t = kth(st[cal & yt], ks["0.01"]); rel = st < t
                vals.append(mapg(ri, rel, ev)); fulls.append(mapg(ri, np.zeros(len(ids), bool), ev))
        HM[g] = dict(map50_gated=float(np.mean(vals)), map50_full=float(np.mean(fulls)), n=len(vals))
        print(f"HALF mAP {g:6s} gated {HM[g]['map50_gated']:.4f}  full {HM[g]['map50_full']:.4f}", flush=True)
    HALF["map50"] = HM
    out["HALF"] = HALF

    # ---------------------------------------------------------------- TWO-STAGE (gradient boosting, then band gate)
    TWO = {}
    s1v, s1t = Z["gb_val"], Z["gb_test"]
    rows = []
    k1_val = []
    for ri, (sv, st) in G["band"]:
        # two thresholds are two order statistics, each adding about 1/(n+1) to the expected release: budget k - 1
        _, t1, t2, k1 = joint(s1v, sv, yv, kv - 1, cL["band"], cF["band"]); k1_val.append(int(k1))
        r1 = s1t < t1; r2 = ~r1 & (st < t2); rel = r1 | r2
        cost = np.where(r1, C_GB, np.where(r2, C_GB + cL["band"], C_GB + cF["band"]))
        rows.append(dict(rc=float(rel[~yt].mean()), rf=float(rel[yt].mean()), n_rf=int(rel[yt].sum()), k1=int(k1),
                         stage1_rc=float(r1[~yt].mean()), saving=saving(cost, yt), map50=mapg(ri, rel),
                         tp_lost=int(TP[ri][rel].sum()), t1=float(t1), t2=float(t2)))
    TWO["VAL"] = rows
    m = lambda k: float(np.mean([r[k] for r in rows]))
    print(f"TWO VAL rc {100*m('rc'):.1f}% rf {100*m('rf'):.2f}% stage1 {100*m('stage1_rc'):.1f}% "
          f"save {[round(100*np.mean([r['saving'][str(p)] for r in rows]),1) for p in PIS]} mAP {m('map50'):.4f} TP lost {m('tp_lost'):.2f}", flush=True)
    res = dict(rc=[], rf=[], s45=[], s10=[], s01=[], exceed=[], tp_lost=[], r1c=[], r1f=[])
    kc = ks["0.01"] - 1
    def thr2(s1, s2, y, k1, k):
        t1 = kth(s1[y], k1); r1 = s1 < t1; k2 = k - int((r1 & y).sum())
        return t1, kth(s2[~r1 & y], k2)
    for cal in cuts:
        ev = ~cal; rc, rf, sv_, tl, a1, b1 = [], [], [], [], [], []
        for (ri, (sv, st)), k1v in zip(G["band"], k1_val):
            k1 = -1 if k1v < 0 else int(round(k1v / max(kv - 1, 1) * kc))     # split share chosen on validation
            t1, t2 = thr2(s1t[cal], st[cal], yt[cal], k1, kc)
            r1 = s1t < t1; r2 = ~r1 & (st < t2); rel = r1 | r2; tl.append(TP[ri][rel & ev].sum())
            a1.append(r1[ev & ~yt].mean()); b1.append(r1[ev & yt].mean())
            cost = np.where(r1, C_GB, np.where(r2, C_GB + cL["band"], C_GB + cF["band"]))
            rc.append(rel[ev & ~yt].mean()); rf.append(rel[ev & yt].mean()); sv_.append(saving(cost[ev], yt[ev]))
        res["rc"].append(float(np.mean(rc))); res["rf"].append(float(np.mean(rf))); res["exceed"].append(float(np.mean(np.array(rf) > B)))
        res["tp_lost"].append(float(np.mean(tl))); res["r1c"].append(float(np.mean(a1))); res["r1f"].append(float(np.mean(b1)))
        for p, nm in ((0.45, "s45"), (0.1, "s10"), (0.01, "s01")):
            res[nm].append(float(np.mean([s[str(p)] for s in sv_])))
    for nm in ("s45", "s10", "s01"):
        x = np.array(res[nm]) - np.array(HALF["gb"]["0.01"]["per_split_" + nm])
        TWO.setdefault("paired_minus_gb", {})[nm] = dict(mean=float(x.mean()), p2_5=float(np.percentile(x, 2.5)),
                                                         p97_5=float(np.percentile(x, 97.5)), share_two_higher=float((x > 0).mean()))
    TWO["k1_val"] = k1_val; TWO["budget_val"] = kv - 1; TWO["budget_half"] = kc
    TWO["HALF"] = {mm: (dict(mean=float(np.mean(v)), p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)))
                        if mm != "exceed" else float(np.mean(v))) for mm, v in res.items()}
    h = TWO["HALF"]
    print(f"TWO HALF rc {100*h['rc']['mean']:.1f}% rf {100*h['rf']['mean']:.2f}% P(rf>1%) {h['exceed']:.2f} "
          f"save45 {100*h['s45']['mean']:.1f} save10 {100*h['s10']['mean']:.1f} save01 {100*h['s01']['mean']:.1f}", flush=True)
    out["TWO"] = TWO

    # ---------------------------------------------------------------- LOSS: released fault instances (band, VAL)
    man = {}
    for row in csv.DictReader(open(a.manifest)):
        man.setdefault("w%06d" % int(row["window_id"]), []).append(row)
    inst = [(i, r_) for i, w in enumerate(ids) for r_ in man.get(w, [])]
    dur = np.array([int(r_["t_end"]) - int(r_["t_start"]) for _, r_ in inst])
    inten = np.array([float(r_["intensity_param"]) for _, r_ in inst]); typ = np.array([r_["fault_type"] for _, r_ in inst])
    widx = np.array([i for i, _ in inst])
    LOSS_ALL = {}
    for gname in ("band", "gb"):
      LOSS = dict(n_instances=len(inst), by_type={}, by_duration={}, by_intensity={})
      rel_all = []
      for ri, (sv, st) in G[gname]:
        rel_all.append(st < kth(sv[yv], kv))
      rel_all = np.array(rel_all)                                     # instances x windows
      lost = rel_all[:, widx]
      for t in sorted(set(typ)):
          k = typ == t; LOSS["by_type"][t] = dict(n=int(k.sum()), released_share=float(lost[:, k].mean()))
      qd = np.quantile(dur, [1 / 3, 2 / 3])
      for nm, k in (("short", dur <= qd[0]), ("mid", (dur > qd[0]) & (dur <= qd[1])), ("long", dur > qd[1])):
          LOSS["by_duration"][nm] = dict(n=int(k.sum()), max_len=int(dur[k].max()), released_share=float(lost[:, k].mean()))
      for t in sorted(set(typ)):
          k0 = typ == t; q = np.quantile(inten[k0], [1 / 3, 2 / 3])
          for nm, k in (("low", inten <= q[0]), ("mid", (inten > q[0]) & (inten <= q[1])), ("high", inten > q[1])):
              kk = k0 & k
              LOSS["by_intensity"][f"{t}|{nm}"] = dict(n=int(kk.sum()), released_share=float(lost[:, kk].mean()))
      print("LOSS by type", {t: round(100 * v['released_share'], 2) for t, v in LOSS['by_type'].items()},
            "by duration", {t: round(100 * v['released_share'], 2) for t, v in LOSS['by_duration'].items()}, flush=True)
      LOSS_ALL[gname] = LOSS
    out["LOSS"] = LOSS_ALL
    out["gb_tail"] = dict(val_faulty_below_0_01=int((Z["gb_val"][yv] < 0.01).sum()), test_faulty_below_0_01=int((Z["gb_test"][yt] < 0.01).sum()),
                          val_tau=kth(Z["gb_val"][yv], kv), n_f_val=int(yv.sum()), n_f_test=int(yt.sum()))
    out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
