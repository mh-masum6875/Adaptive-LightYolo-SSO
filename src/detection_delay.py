"""Detection delay of the faults that the full detector finds.

A fault is reported when its 64-sample window is complete, so its delay is 64 - t_start samples.
A fault counts as found when a full-detector box of the same class overlaps its label box with
IoU >= 0.5 at confidence >= 0.25 (greedy by confidence), pooled over the three loc_hard runs.
Usage: python detection_delay.py MANIFEST.csv heldout_scores.pkl.gz OUT.json"""
import gzip, json, pickle, sys
import numpy as np, pandas as pd

CLS = {"spike": 0, "stuck": 1, "drift": 2, "noise": 3}
# intensity-third edges of the benchmark (results/loss_by_fault_type.json, intensity_cuts)
CUTS = {"drift": [2.6526593333333333, 3.3494026666666668], "noise": [2.016149, 2.510388],
        "spike": [3.6802513333333335, 4.384111333333333], "stuck": [1.963192, 2.384443]}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-12)


def found(run, conf=0.25, thr=0.5):
    out = []
    for lab, det in zip(run["test_labels"], run["test_dets"]):
        L = [(int(c), ((x - w / 2) * 640, (y - h / 2) * 640, (x + w / 2) * 640, (y + h / 2) * 640)) for c, x, y, w, h in lab]
        m = [False] * len(L)
        for d in sorted([d for d in det if d[4] >= conf], key=lambda d: -d[4]):
            best, bi = -1, 0.0
            for i, (c, b) in enumerate(L):
                if m[i] or c != int(d[5]): continue
                v = iou(b, d[:4])
                if v > bi: bi, best = v, i
            if best >= 0 and bi >= thr: m[best] = True
        out.append([(c, b[0], mm) for (c, b), mm in zip(L, m)])
    return out


def main(man_path, pkl_path, out_path):
    man = pd.read_csv(man_path); runs = pickle.load(gzip.open(pkl_path, "rb"))["runs"]
    tid = [int(t[1:]) for t in runs[0]["test_ids"]]
    mt = man[man.window_id.isin(tid)].copy(); mt["cls"] = mt.fault_type.map(CLS)
    rows = []
    for ri, run in enumerate(runs):
        for w, labs in zip(tid, found(run)):
            mr = mt[mt.window_id == w]
            for c, x0, mm in labs:
                cand = mr[mr.cls == c]; r = cand.loc[(cand.t_start - x0 / 640 * 64).abs().idxmin()]
                rows.append(dict(run=ri, ftype=r.fault_type, d=64 - int(r.t_start), inten=r.intensity_param, found=bool(mm)))
    R = pd.DataFrame(rows); det = R[R.found]
    thirds = {}
    for ft, g in det.groupby("ftype"):
        med = pd.Series(g.d.values).groupby(np.digitize(g.inten, CUTS[ft])).median(); thirds[ft] = {int(k): float(v) for k, v in med.items()}
    res = dict(found_share=round(float(R.found.mean()), 4), median=float(det.d.median()),
               iqr=[float(x) for x in det.d.quantile([0.25, 0.75])],
               by_type={k: float(v) for k, v in det.groupby("ftype").d.median().items()}, intensity_third_medians=thirds,
               max_gap_between_thirds=max(max(v.values()) - min(v.values()) for v in thirds.values()))
    json.dump(res, open(out_path, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
