"""Leave-one-fault-type-out for the raw-signal gates (1D-CNN, gradient boosting).
Train/selection/calibration exclude every faulty window that contains the held-out type; test reports the release
rate of fault-free windows, of faulty windows whose faults are all of the held-out type ('pure'), of faulty windows
containing it ('any'), and of faulty windows without it ('seen')."""
import os
import numpy as np, csv, json, sys, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.argv = ['x', os.environ.get('P3_RAW_DIR', 'raw_data'), '/dev/null']
import lib1d as L1
D = sys.argv[1]
types = {}
for r in csv.DictReader(open(D + '/manifest.csv')):
    types.setdefault('w%06d' % int(r['window_id']), set()).add(r['fault_type'])
json.dump({k: sorted(v) for k, v in types.items()}, open('window_fault_types.json', 'w'))
ids = {s: [l.strip() for l in open(f'{D}/{s}.txt') if l.strip()] for s in ('train', 'val', 'test')}
pos = L1.pos; X = L1.X
gb_feats = None
import runpy
G = runpy.run_path('rungb.py', run_name='x')
Fall = G['F']                                     # features for all windows, same order as X
def arr(s, A): return A[[pos[i] for i in ids[s]]]
ty = {s: [types.get(i, set()) for i in ids[s]] for s in ids}
res = {}
for t in ['spike', 'stuck', 'drift', 'noise']:
    keep = {s: np.array([(len(v) == 0) or (t not in v) for v in ty[s]]) for s in ('train', 'val')}
    y = {s: np.array([len(v) > 0 for v in ty[s]]) for s in ids}
    te = ty['test']
    m_clean = ~y['test']; m_pure = np.array([len(v) > 0 and v == {t} for v in te])
    m_any = np.array([t in v for v in te]); m_seen = np.array([len(v) > 0 and t not in v for v in te])
    def report(st, sv, yv):
        sf = np.sort(sv[yv]); tau = sf[int(np.floor(0.01 * len(sf)))]; rel = st < tau
        return dict(rc=float(rel[m_clean].mean()), rf_pure=float(rel[m_pure].mean()), rf_any=float(rel[m_any].mean()),
                    rf_seen=float(rel[m_seen].mean()), n_pure=int(m_pure.sum()), n_any=int(m_any.sum()))
    out = {}
    # gradient boosting
    Ftr, Fva, Fte = (arr(s, Fall) for s in ('train', 'val', 'test'))
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, early_stopping=False)
    m.fit(Ftr[keep['train']], y['train'][keep['train']])
    out['gb'] = [report(m.predict_proba(Fte)[:, 1], m.predict_proba(Fva[keep['val']])[:, 1], y['val'][keep['val']])]
    # 1D-CNN, three seeds (same recipe as lib1d.run, masked data)
    cn = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed); np.random.seed(seed)
        tr, va, tst = (L1.feats(arr(s, X), 'raw+norm') for s in ('train', 'val', 'test'))
        tr, ytr = tr[keep['train']], y['train'][keep['train']].astype(np.float32)
        va, yva = va[keep['val']], y['val'][keep['val']]
        net = L1.CNN(tr.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        lf = torch.nn.BCEWithLogitsLoss(); Ttr, Ytr = torch.tensor(tr), torch.tensor(ytr); best = (-1, None, None)
        def sc(a):
            net.eval()
            with torch.no_grad(): return torch.sigmoid(net(torch.tensor(a))).numpy()
        for ep in range(40):
            net.train(); perm = torch.randperm(len(Ttr))
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; opt.zero_grad(); lf(net(Ttr[j]), Ytr[j]).backward(); opt.step()
            sv = sc(va); au = roc_auc_score(yva, sv)
            if au > best[0]: best = (au, sv, sc(tst))
        cn.append(report(best[2], best[1], yva))
    out['cnn'] = cn
    res[t] = out
    print(t, json.dumps({k: {kk: round(np.mean([d[kk] for d in v]), 4) for kk in v[0]} for k, v in out.items()}), flush=True)
json.dump(res, open('lofo_raw.json', 'w'), indent=1)
