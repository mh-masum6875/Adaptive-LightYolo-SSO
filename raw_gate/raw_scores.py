"""Per-window validation and test scores of the raw-signal gates (1D-CNN on raw + standardised input, three seeds;
gradient boosting, deterministic), for thresholds set on held-out data. Usage: python raw_scores.py <raw_data_dir> out.npz"""
import sys, runpy, numpy as np, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn
D, OUT = sys.argv[1], sys.argv[2]
src = open('run1d.py').read().split('F_DET = ')[0]
g = {'__name__': 'raw1d'}; sys.argv = ['run1d.py', D, '/dev/null']; exec(compile(src, 'run1d.py', 'exec'), g)
def cnn_scores(seed, epochs=40):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = (g['feats'](a, 'raw+norm') for a in (g['Xtr'], g['Xva'], g['Xte']))
    net = g['CNN'](tr.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(); Ttr, Ytr = torch.tensor(tr), torch.tensor(g['ytr'])
    def score(a):
        net.eval()
        with torch.no_grad(): return torch.sigmoid(net(torch.tensor(a))).numpy()
    best = (-1, None, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Ttr))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]; opt.zero_grad(); lossf(net(Ttr[j]), Ytr[j]).backward(); opt.step()
        sv = score(va); au = g['roc_auc_score'](g['yva'], sv)
        if au > best[0]: best = (au, sv, score(te))
    return best[1], best[2]
out = {}
for s in (0, 1, 2):
    v, t = cnn_scores(s); out[f'cnn{s}_val'] = v; out[f'cnn{s}_test'] = t
    print('cnn', s, 'test AUROC', round(g['roc_auc_score'](g['yte'], t), 4), flush=True)
sys.argv = ['rungb.py', D, '/dev/null']
gb = runpy.run_path('rungb.py', run_name='gbx')        # fits and prints the three (identical) seeds
m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, early_stopping=False).fit(gb['Ftr'], gb['ytr'])
out['gb_val'] = m.predict_proba(gb['Fva'])[:, 1]; out['gb_test'] = m.predict_proba(gb['Fte'])[:, 1]
L = lambda s: np.array([l.strip() for l in open(f'{D}/{s}.txt') if l.strip()])
np.savez_compressed(OUT, val_ids=L('val'), test_ids=L('test'), y_val=g['yva'].astype(np.int8), y_test=g['yte'].astype(np.int8),
                    sklearn=sklearn.__version__, torch=torch.__version__, **out)
print('saved', OUT, 'sklearn', sklearn.__version__, 'torch', torch.__version__)
