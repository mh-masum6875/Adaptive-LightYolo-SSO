"""Detection-aware release threshold: control the share of the full detector's true detections lost.

For a gate score s and threshold t, a released window i loses T_i true detections, the number of its fault boxes
that the full detector finds at the deployment confidence (0.25, IoU 0.5, class-matched). The loss of window i is
    l_i(t) = T_i 1{s_i < t},   0 <= l_i <= B = 3   (a window carries at most three faults),
which is non-decreasing in t. Conformal risk control (Angelopoulos et al., ICLR 2024) on n calibration windows
chooses the largest t with
    (sum_i l_i(t) + B) / (n + 1) <= a_abs,
and then E[l_{n+1}(t)] <= a_abs for an exchangeable test window. Here a_abs = a * (mean T over the calibration
windows), so that a is the target share of true detections lost; because that level is estimated from the same
windows, the guarantee on the share is approximate and the held-out protocol checks it.

HELD-OUT protocol only (as heldout_calibration.py, same 200 stratified cuts of the test split, same seed): one half
calibrates, the other half evaluates. Gates: band gate (9 instances) and the raw-signal gradient-boosting gate (one
gate, scored against each of the 3 detector runs). For comparison, the window rule (k = floor(b n_f), b = 1%) is
recomputed on the same cuts.

  python src/detection_rule.py --scores heldout_scores.pkl.gz --raw raw_scores.npz --manifest manifest.csv \
      --out results/detection_rule.json
"""
from __future__ import annotations
import argparse, csv, gzip, json, os, pickle, sys, time
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import map_from
from gate_controls import window_matches
from backbone_gate import head_gflops
from heldout_calibration import kth, saving, C_GB

BMAX = 3
ALPHAS = (0.005, 0.01, 0.02)


def det_threshold(s, T, alpha):
    """largest threshold t (released: s < t) with (sum T_i 1{s_i < t} + BMAX) / (n + 1) <= alpha * mean(T)"""
    n = len(s); o = np.argsort(s, kind="stable"); ss = s[o]; cum = np.concatenate([[0], np.cumsum(T[o])])
    a_abs = alpha * T.mean()
    ok = np.where((cum + BMAX) / (n + 1) <= a_abs)[0]          # m windows released (prefix of length m), m = 0..n
    m = int(ok[-1]) if len(ok) else -1
    if m < 0:
        return -np.inf
    return float(ss[m]) if m < n else np.inf


def stat(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--map-splits", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    R = pickle.load(gzip.open(a.scores)); Z = np.load(a.raw)
    runs = R["runs"]; r0 = runs[0]; ids = list(r0["test_ids"])
    assert all(list(r["test_ids"]) == ids for r in runs) and list(Z["test_ids"]) == ids
    yt = r0["test_y"].astype(bool)
    cum, tot = r0["cum_gflops"], r0["total_gflops"]
    C21, HW21 = int(r0["channels"]["21"]), r0["hw"]["21"]
    hd = head_gflops(512, C21, HW21, "band_avgmax", 64)
    cL, cF = (cum[21] + hd) / tot, (tot + hd) / tot
    nc, img = int(r0["nc"]), int(r0["img"])
    G = {"band": [(ri, run["scores"][f"band_avgmax_h64|{hs}"][1]) for ri, run in enumerate(runs) for hs in range(3)],
         "gb": [(ri, Z["gb_test"]) for ri in range(len(runs))]}
    cost_of = {"band": lambda rel: np.where(rel, cL, cF), "gb": lambda rel: np.where(rel, C_GB, C_GB + 1.0)}
    TP = [np.array([window_matches(d, l, img)[0].sum() for d, l in zip(r["test_dets"], r["test_labels"])]) for r in runs]
    NB = np.array([len(l) for l in r0["test_labels"]])
    assert max(t.max() for t in TP) <= BMAX and NB.max() <= BMAX

    rng = np.random.default_rng(2026)
    F_, C_ = np.where(yt)[0], np.where(~yt)[0]
    cuts = []
    for _ in range(a.splits):
        f, c = rng.permutation(F_), rng.permutation(C_)
        cal = np.zeros(len(ids), bool); cal[f[: len(f) // 2]] = True; cal[c[: len(c) // 2]] = True
        cuts.append(cal)
    nfc = int((cuts[0] & yt).sum()); kwin = int(np.floor(0.01 * nfc))

    out = dict(bmax=BMAX, alphas=list(ALPHAS), splits=a.splits, n_cal=int(cuts[0].sum()), n_f_cal=nfc, k_window=kwin,
               tp_per_window=float(np.mean([t.mean() for t in TP])),
               faulty_with_no_tp=float(np.mean([(t[yt] == 0).mean() for t in TP])),
               boxes_found_by_full=float(np.mean([t.sum() / NB.sum() for t in TP])))
    rules = {f"det{al}": ("det", al) for al in ALPHAS} | {"win0.01": ("win", 0.01)}
    for g in G:
        res = {r_: dict(rc=[], rf=[], lost=[], lost_abs=[], a_abs=[], s45=[], s10=[], s01=[], rf_notp=[]) for r_ in rules}
        for cal in cuts:
            ev = ~cal
            for r_, (kind, al) in rules.items():
                acc = {m: [] for m in res[r_]}
                for ri, st in G[g]:
                    T = TP[ri]
                    t = det_threshold(st[cal], T[cal], al) if kind == "det" else kth(st[cal & yt], kwin)
                    rel = st < t
                    acc["rc"].append(rel[ev & ~yt].mean()); acc["rf"].append(rel[ev & yt].mean())
                    acc["lost"].append(T[rel & ev].sum() / T[ev].sum())
                    acc["lost_abs"].append((T * rel)[ev].mean())
                    acc["a_abs"].append(al * T[cal].mean())
                    sv = saving(cost_of[g](rel[ev]), yt[ev])
                    for p, nm in ((0.45, "s45"), (0.1, "s10"), (0.01, "s01")):
                        acc[nm].append(sv[str(p)])
                    rfe = rel & ev & yt
                    acc["rf_notp"].append(float((T[rfe] == 0).mean()) if rfe.any() else np.nan)
                for m, v in acc.items():
                    res[r_][m].append(float(np.nanmean(v)) if m == "rf_notp" else float(np.mean(v)))
                res[r_].setdefault("exceed", []).append(float(np.mean(np.array(acc["lost"]) > al)) if kind == "det"
                                                         else float(np.mean(np.array(acc["rf"]) > al)))
                res[r_].setdefault("abs_exceed", []).append(float(np.mean(np.array(acc["lost_abs"]) > np.array(acc["a_abs"]))))
        out[g] = {}
        for r_, d in res.items():
            out[g][r_] = {m: (stat(v) if m not in ("exceed", "abs_exceed", "rf_notp") else float(np.nanmean(v))) for m, v in d.items()}
            out[g][r_]["per_split_s45"] = d["s45"]; out[g][r_]["per_split_rc"] = d["rc"]
            h = out[g][r_]
            print(f"{g:5s} {r_:9s} rc {100*h['rc']['mean']:5.1f}%  rf {100*h['rf']['mean']:5.2f}%  "
                  f"lost {100*h['lost']['mean']:.3f}% [{100*h['lost']['p2_5']:.2f},{100*h['lost']['p97_5']:.2f}]  "
                  f"P(>target) {h['exceed']:.2f}  lost/window {h['lost_abs']['mean']:.4f} vs level {h['a_abs']['mean']:.4f}  "
                  f"s45 {100*h['s45']['mean']:.1f} s10 {100*h['s10']['mean']:.1f} s01 {100*h['s01']['mean']:.1f}  "
                  f"released faulty with no TP {100*h['rf_notp']:.0f}%", flush=True)
        # paired gain of the detection rule at 1% over the window rule at 1%
        for nm in ("s45", "rc"):
            x = np.array(res["det0.01"][nm]) - np.array(res["win0.01"][nm])
            out[g][f"paired_det_minus_win_{nm}"] = dict(stat(x), share_positive=float((x > 0).mean()))
    # mAP on evaluation halves at det 1% (first map-splits cuts, detector-seed-0 gate instance per run)
    MP = {}
    for g in G:
        vals, fulls = [], []
        for cal in cuts[: a.map_splits]:
            ev = np.where(~cal)[0]
            for ri, st in G[g][:: (3 if g == "band" else 1)]:
                rel = st < det_threshold(st[cal], TP[ri][cal], 0.01)
                r = runs[ri]
                vals.append(map_from([np.zeros((0, 6), np.float32) if rel[i] else r["test_dets"][i] for i in ev],
                                     [r["test_labels"][i] for i in ev], img, nc)["map50"])
                fulls.append(map_from([r["test_dets"][i] for i in ev], [r["test_labels"][i] for i in ev], img, nc)["map50"])
        MP[g] = dict(map50_gated=float(np.mean(vals)), map50_full=float(np.mean(fulls)), n=len(vals))
        print(f"mAP {g}: gated {MP[g]['map50_gated']:.4f} full {MP[g]['map50_full']:.4f}", flush=True)
    out["map50_det0.01"] = MP
    # released fault instances by type at det 1% (all windows calibrated on the first cut; evaluation half only)
    man = {}
    for row in csv.DictReader(open(a.manifest)):
        man.setdefault("w%06d" % int(row["window_id"]), []).append(row)
    inst = [(i, r_) for i, w in enumerate(ids) for r_ in man.get(w, [])]
    widx = np.array([i for i, _ in inst]); typ = np.array([r_["fault_type"] for _, r_ in inst])
    inten = np.array([float(r_["intensity_param"]) for _, r_ in inst])
    LOSS = {}
    for g in G:
        sh = {t: [] for t in sorted(set(typ))}; low_spike = []
        for cal in cuts[:50]:
            ev = ~cal
            for ri, st in G[g]:
                rel = st < det_threshold(st[cal], TP[ri][cal], 0.01)
                keep = ev[widx]
                for t in sh:
                    k = (typ == t) & keep; sh[t].append(rel[widx][k].mean())
                q = np.quantile(inten[typ == "spike"], 1 / 3); k = (typ == "spike") & (inten <= q) & keep
                low_spike.append(rel[widx][k].mean())
        LOSS[g] = dict(by_type={t: float(np.mean(v)) for t, v in sh.items()}, spike_low=float(np.mean(low_spike)))
        print("released instances", g, {t: round(100 * v, 2) for t, v in LOSS[g]["by_type"].items()},
              "weak spikes", round(100 * LOSS[g]["spike_low"], 2), flush=True)
    out["LOSS_det0.01"] = LOSS
    out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out, out["runtime_s"], "s")


if __name__ == "__main__":
    main()
