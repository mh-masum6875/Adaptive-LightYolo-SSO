"""Engineered-feature gradient-boosting gate on the raw 4x64 signal, same protocol."""
import numpy as np, csv, sys, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
D = sys.argv[1]
z = np.load(D + '/raw.part.npz'); ids = list(z['ids']); X = z['x'].astype(np.float64)
pos = {k: i for i, k in enumerate(ids)}
faulty = set('w%06d' % int(r['window_id']) for r in csv.DictReader(open(D + '/manifest.csv')))
def feats(x):
    t = np.arange(64) - 31.5
    f = []
    for m in range(4):
        s = x[:, m]; med = np.median(s, 1, keepdims=True); sd = s.std(1); d = np.diff(s, axis=1)
        slope = (s * t).sum(1) / (t * t).sum(); res = s - s.mean(1, keepdims=True) - slope[:, None] * t
        # longest run of identical consecutive values
        eq = (d == 0).astype(int); run = np.zeros(len(s)); cur = np.zeros(len(s))
        for j in range(63): cur = (cur + 1) * eq[:, j]; run = np.maximum(run, cur)
        # rolling 8-sample std: max / median
        w = np.lib.stride_tricks.sliding_window_view(s, 8, axis=1).std(-1)
        f += [sd, np.ptp(s, 1), np.abs(d).max(1), np.abs(s - med).max(1), slope, res.std(1), run,
              w.max(1), np.median(w, 1), w.max(1) / (np.median(w, 1) + 0.5), np.abs(d).max(1) / (np.median(np.abs(d), 1) + 0.5)]
    return np.stack(f, 1)
F = feats(X)
def load(s):
    L = [l.strip() for l in open(f'{D}/{s}.txt') if l.strip()]
    return F[[pos[l] for l in L]], np.array([l in faulty for l in L])
Ftr, ytr = load('train'); Fva, yva = load('val'); Fte, yte = load('test')
res = []
for seed in [0, 1, 2]:
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed,
                                       early_stopping=False).fit(Ftr, ytr)
    sv = m.predict_proba(Fva)[:, 1]; st = m.predict_proba(Fte)[:, 1]
    sf = np.sort(sv[yva]); tau = sf[int(np.floor(0.01 * len(sf)))]
    rel = st < tau
    r = dict(seed=seed, auroc_val=roc_auc_score(yva, sv), auroc_test=roc_auc_score(yte, st),
             rc=float(rel[~yte].mean()), rf=float(rel[yte].mean()), n_rf=int(rel[yte].sum()))
    res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(sys.argv[2], 'w'), indent=1)
