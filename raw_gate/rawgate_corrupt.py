"""Raw-signal gradient-boosting gate under the deployment corruptions of gate_common.corrupt (packet loss 10% and 20%,
one modality missing), applied to the scaled 4 x 64 readings exactly as the image-level corruption acts on them.
Gate and thresholds come from uncorrupted data:
  VAL   threshold from the validation split (k = floor(0.01 n_f) = 6)
  HALF  window rule (k = 3) and detection rule (eps = 1%, detection_rule) set on the uncorrupted calibration half of each of
        the same 200 cuts, evaluated on the corrupted evaluation half (release rates only; the detector was not rerun)

  python rawgate_corrupt.py <analysis_1d dir> raw_scores.npz heldout_scores.pkl.gz out.json
"""
import sys, os, json, gzip, pickle, hashlib, runpy
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
D, RAWS, R3, OUT = sys.argv[1:5]


def rng_for(name, tag):                          # gate_common._rng_for
    return np.random.default_rng(int(hashlib.md5((name + "|" + tag).encode()).hexdigest()[:8], 16))


def corrupt_raw(x, kind, name):
    """x: 4 x 64 uint8 readings; same result as gate_common.corrupt on the rendered 256 x 256 image"""
    g = x.copy()
    if kind.startswith("drop"):
        p = float(kind[4:]) / 100.0
        lost = rng_for(name, kind).random(64) < p; lost[0] = False
        for t in range(1, 64):
            if lost[t]:
                g[:, t] = g[:, t - 1]
        return g
    k = int(kind[4:])
    g[k, :] = np.uint8(np.clip(np.round(x[k].astype(np.float64).mean()), 0, 255))
    return g


def main():
    sys.argv = ["rungb.py", D, "/dev/null"]
    gb = runpy.run_path("rungb.py", run_name="gbx")         # features and splits as in raw_scores.py (run from exp1d)
    feats = gb["feats"]
    z = np.load(D + "/raw.part.npz"); ids = list(z["ids"]); X = z["x"]
    pos = {k: i for i, k in enumerate(ids)}
    L = lambda s: [l.strip() for l in open(f"{D}/{s}.txt") if l.strip()]
    te = L("test")
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, early_stopping=False).fit(gb["Ftr"], gb["ytr"])
    Z = np.load(RAWS)
    assert list(Z["test_ids"]) == te
    st0 = m.predict_proba(gb["Fte"])[:, 1]; sv = m.predict_proba(gb["Fva"])[:, 1]
    assert np.array_equal(st0, Z["gb_test"]) and np.array_equal(sv, Z["gb_val"]), "model does not reproduce raw_scores.npz"
    yv, yt = gb["yva"].astype(bool), gb["yte"].astype(bool)
    Xte = np.stack([X[pos[w]] for w in te]).astype(np.uint8)
    # check against the image-level corruption for a few windows
    from gate_common import corrupt
    for w in te[:25]:
        x = X[pos[w]].astype(np.uint8); img = np.repeat(np.repeat(x, 64, 0), 4, 1)
        for kind in ("drop10", "drop20", "miss0", "miss2"):
            assert np.array_equal(corrupt(img, kind, 4, w)[::64, ::4], corrupt_raw(x, kind, w)), (w, kind)
    # thresholds and per-cut setup as heldout_calibration / detection_rule
    from heldout_calibration import kth
    from detection_rule import det_threshold
    from gate_controls import window_matches
    R = pickle.load(gzip.open(R3)); runs = R["runs"]; assert list(runs[0]["test_ids"]) == te
    TP = [np.array([window_matches(d, l, int(runs[0]["img"]))[0].sum() for d, l in zip(r["test_dets"], r["test_labels"])]) for r in runs]
    rng = np.random.default_rng(2026); F_, C_ = np.where(yt)[0], np.where(~yt)[0]; cuts = []
    for _ in range(200):
        f, c = rng.permutation(F_), rng.permutation(C_); cal = np.zeros(len(te), bool); cal[f[: len(f) // 2]] = True; cal[c[: len(c) // 2]] = True
        cuts.append(cal)
    tval = kth(sv[yv], int(np.floor(0.01 * yv.sum())))
    out = dict(sklearn=sklearn.__version__, val_threshold=tval, conditions={})
    for kind in ("none", "drop10", "drop20", "miss0", "miss1", "miss2", "miss3"):
        Xc = Xte if kind == "none" else np.stack([corrupt_raw(x, kind, w) for x, w in zip(Xte, te)])
        sc = m.predict_proba(feats(Xc.astype(np.float64)))[:, 1]
        if kind == "none":
            assert np.array_equal(sc, st0)
        rel = sc < tval
        row = dict(val_rc=float(rel[~yt].mean()), val_rf=float(rel[yt].mean()), auroc=None)
        from sklearn.metrics import roc_auc_score
        row["auroc"] = float(roc_auc_score(yt, sc))
        hw, hd = dict(rc=[], rf=[]), dict(rc=[], rf=[])
        for cal in cuts:
            ev = ~cal
            t = kth(st0[cal & yt], 3); r_ = sc < t
            hw["rc"].append(r_[ev & ~yt].mean()); hw["rf"].append(r_[ev & yt].mean())
            rc_, rf_ = [], []
            for ri in range(len(runs)):
                t = det_threshold(st0[cal], TP[ri][cal], 0.01); r_ = sc < t
                rc_.append(r_[ev & ~yt].mean()); rf_.append(r_[ev & yt].mean())
            hd["rc"].append(np.mean(rc_)); hd["rf"].append(np.mean(rf_))
        row.update(half_win_rc=float(np.mean(hw["rc"])), half_win_rf=float(np.mean(hw["rf"])),
                   half_det_rc=float(np.mean(hd["rc"])), half_det_rf=float(np.mean(hd["rf"])))
        out["conditions"][kind] = row
        print(kind, {k: round(100 * v, 2) if k != "auroc" else round(v, 4) for k, v in row.items()}, flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
