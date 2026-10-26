# -*- coding: utf-8 -*-
"""Supplementary analyses on the 1,470 loc_hard test windows (no network needed for parts 1 and 3).

1. Raw-signal statistic gates: range, SD, largest step, largest deviation from the band median, each
   taken as the maximum over the four bands of the 64-sample signal recovered from the window image.
   The threshold is set ON THE TEST SPLIT so that at most 1% of faulty windows fall below it, which
   favours these baselines.
2. Exported Pi gate (detector seed 0, gate seed 0, threshold from gate_config.json) on the whole test split,
   from the scores written by the Pi pack (exported_gate_scores.npz: pf = gate output, y = faulty).
3. Flat bands: share of windows with at least one band that is constant over the window.

usage: python p3_supplement.py <pi_windows dir> <exported_gate_scores.npz> <gate_config.json> <out.json>
"""
import csv, json, sys
import numpy as np
from PIL import Image
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

win, scores, cfg, out = sys.argv[1:5]
rows = list(csv.DictReader(open(f"{win}/labels.csv")))
X = np.array([np.array(Image.open(f"{win}/{r['id']}.png")).astype(float)[::64, ::4] for r in rows])   # N x 4 x 64
y = np.array([int(r["faulty"]) for r in rows])
S = {"range": (X.max(2) - X.min(2)).max(1), "sd": X.std(2).max(1),
     "max_step": np.abs(np.diff(X, axis=2)).max(2).max(1),
     "max_dev": np.abs(X - np.median(X, 2, keepdims=True)).max(2).max(1)}
nf = int(y.sum()); R = {"n_test": len(y), "n_faulty": nf, "raw": {}}
for k, s in S.items():
    t = np.sort(s[y == 1])[int(0.01 * nf)]
    R["raw"][k] = {"auroc": float(roc_auc_score(y, s)), "release_clean": float((s[y == 0] < t).mean()),
                   "release_faulty": float((s[y == 1] < t).mean())}
d = np.load(scores); thr = json.load(open(cfg))["threshold"]
rel = d["pf"] < thr; yy = d["y"]
kf = int(rel[yy == 1].sum())
R["exported_gate"] = {"threshold": thr, "release_clean": float(rel[yy == 0].mean()), "released_faulty": kf,
                      "release_faulty": kf / int(yy.sum()), "auroc": float(roc_auc_score(yy, d["pf"]))}
flat = (X.max(2) == X.min(2)).any(1)
R["flat_band"] = {"clean": float(flat[y == 0].mean()), "faulty": float(flat[y == 1].mean())}
def cp(x, n):
    return [float(beta.ppf(0.025, x, n - x + 1)) if x else 0.0, float(beta.ppf(0.975, x + 1, n - x))]
R["cp_6_of_662"] = cp(6, nf)
json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))
