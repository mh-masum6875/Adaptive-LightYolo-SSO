"""Analyse the detector retrained on the held-out-node (node0) and later-period (time) splits.

Usage (from this folder, with the LightYolo-SSO root on PYTHONPATH):  RAW_DIR=<folder with raw.part.npz and manifest.csv> python -c "import sys; sys.path.insert(0, 'src'); from shifted_detector import analyse; print(analyse('node0', 'results/shifted_detector_node0.pkl.gz'))"
Calibration on test_cal windows, evaluation on test_eval windows (splits/membership.json).
Gates: backbone band gate (3 head seeds, trained with the retrained detector) and the raw-signal
gradient-boosting gate refitted on the split's own training windows. Rules: window rule (b = 1%),
detection rule (5) with eps = 1%, and the fixed-level variant a = eps * B_train."""
import sys, os, gzip, pickle, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
_cwd = os.getcwd(); os.chdir(REPO)
from gate_controls import window_matches
from backbone_gate import head_gflops
from heldout_calibration import kth, saving, C_GB
from detection_rule import det_threshold, BMAX
os.chdir(_cwd)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

D = os.environ.get('RAW_DIR', 'raw_data')   # raw readings of the benchmark windows (raw.part.npz) and manifest.csv
KIT = os.path.join(REPO, 'splits')
EPS = 0.01

_zr = np.load(D + '/raw.part.npz'); _X = _zr['x'].astype(np.float64)
_man = {}
for row in csv.DictReader(open(D + '/manifest.csv')):
    _man.setdefault('w%06d' % int(row['window_id']), []).append(row)
_src = open(os.path.join(REPO, 'raw_gate', 'rungb.py')).read().split('F = feats(X)')[0]
_g = {}; exec('import numpy as np\ndef feats' + _src.split('def feats')[1], _g)
_F = _g['feats'](_X)
_y = np.array([('w%06d' % i) in _man for i in range(len(_X))])
_wid = lambda w: int(os.path.basename(w).split('.')[0][1:])


def _det_fixed(s, T, a_abs):
    n = len(s); o = np.argsort(s, kind='stable'); ss = s[o]; cum_ = np.concatenate([[0], np.cumsum(T[o])])
    ok = np.where((cum_ + BMAX) / (n + 1) <= a_abs)[0]; m = int(ok[-1]) if len(ok) else -1
    return -np.inf if m < 0 else (float(ss[m]) if m < n else np.inf)


def analyse(name, pkl, membership=KIT + '/membership.json'):
    R = pickle.load(gzip.open(pkl)); run = R['runs'][0] if 'runs' in R else R
    ids = [ 'w%06d' % _wid(w) for w in run['test_ids']]; pos = {w: j for j, w in enumerate(ids)}
    y = run['test_y'].astype(bool); img = int(run['img'])
    T = np.array([window_matches(d, l, img)[0].sum() for d, l in zip(run['test_dets'], run['test_labels'])])
    nlab = np.array([len(l) for l in run['test_labels']])
    cum, tot = run['cum_gflops'], run['total_gflops']
    hd = head_gflops(512, int(run['channels']['21']), run['hw']['21'], 'band_avgmax', 64)
    cL, cF = (cum[21] + hd) / tot, (tot + hd) / tot
    M = json.load(open(membership))[name]
    cal = np.zeros(len(ids), bool); ev = np.zeros(len(ids), bool)
    cal[[pos[w] for w in M['test_cal'] if w in pos]] = True; ev[[pos[w] for w in M['test_eval'] if w in pos]] = True
    tr = ['w%06d' % _wid(l.strip()) for l in open(f'{KIT}/{name}_train.txt') if l.strip()]
    Btr = float(np.mean([len(_man.get(w, [])) for w in tr]))
    out = {'name': name, 'n_cal': int(cal.sum()), 'n_eval': int(ev.sum()), 'n_f_cal': int((cal & y).sum()),
           'n_f_eval': int((ev & y).sum()), 'B_train': Btr, 'a_abs': EPS * Btr,
           'full_recall_eval': float(T[ev].sum() / max(nlab[ev].sum(), 1)), 'Tbar_cal': float(T[cal].mean())}

    def summ(rel, costf):
        sv = saving(costf(rel[ev]), y[ev])
        return dict(rc=float(rel[ev & ~y].mean()), rf=float(rel[ev & y].mean()),
                    lost=float(T[rel & ev].sum() / T[ev].sum()), lost_abs=float((T * rel)[ev].mean()),
                    s45=sv['0.45'], s10=sv['0.1'], s01=sv['0.01'])

    def rules(s, costf):
        k = int(np.floor(EPS * (cal & y).sum()))
        th = {'win': kth(s[cal & y], k), 'det': det_threshold(s[cal], T[cal], EPS), 'det_fixed': _det_fixed(s[cal], T[cal], EPS * Btr)}
        return {r: summ(s < t, costf) for r, t in th.items()}

    band = []
    for hs in range(3):
        s = run['scores'][f'band_avgmax_h64|{hs}'][1]
        res = rules(s, lambda rel: np.where(rel, cL, cF)); res['auroc_eval'] = float(roc_auc_score(y[ev], s[ev])); band.append(res)
    out['band'] = {r: {m: float(np.mean([b[r][m] for b in band])) for m in band[0]['win']} for r in ('win', 'det', 'det_fixed')}
    out['band']['auroc_eval'] = float(np.mean([b['auroc_eval'] for b in band]))

    trm = np.zeros(len(_X), bool); trm[[_wid(w) for w in tr]] = True
    gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, early_stopping=False).fit(_F[trm], _y[trm])
    sg = gb.predict_proba(_F[[_wid(w) for w in ids]])[:, 1]
    out['gb'] = rules(sg, lambda rel: np.where(rel, C_GB, C_GB + 1.0)); out['gb']['auroc_eval'] = float(roc_auc_score(y[ev], sg[ev]))
    return out


def show(o):
    print(o['name'], {k: o[k] for k in ('n_cal', 'n_f_cal', 'n_eval', 'n_f_eval', 'full_recall_eval', 'Tbar_cal', 'a_abs')})
    for g in ('band', 'gb'):
        print(' ', g, 'AUROC', round(o[g]['auroc_eval'], 3))
        for r in ('win', 'det', 'det_fixed'):
            print('   ', r, {m: round(100 * v, 2) for m, v in o[g][r].items() if m != 'lost_abs'}, 'lost_abs', round(o[g][r]['lost_abs'], 4))
