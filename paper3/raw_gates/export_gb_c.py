"""Export the gradient-boosting gate (seed 0) to gb_model.h for gb_gate.c, with the test windows and the
scikit-learn test probabilities that gb_gate.c checks itself against.
Usage: python export_gb_c.py <raw_data_dir>"""
import sys, runpy, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
D = sys.argv[1]
sys.argv = ['rungb.py', D, '/dev/null']
g = runpy.run_path('rungb.py', run_name='x')
m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0,
                                   early_stopping=False).fit(g['Ftr'], g['ytr'])
trees = [p[0].nodes for p in m._predictors]
root, off = [], 0
FI, TH, LE, RI, LF, VA = [], [], [], [], [], []
for n in trees:
    root.append(off)
    FI += n['feature_idx'].tolist(); TH += n['num_threshold'].tolist()
    LE += (n['left'] + off).tolist(); RI += (n['right'] + off).tolist()
    LF += n['is_leaf'].astype(int).tolist(); VA += n['value'].tolist()
    off += len(n)
def arr(t, name, v, fmt):
    return f"static const {t} {name}[{'NT' if name == 'ROOT' else 'NN'}]={{" + ",".join(fmt(x) for x in v) + "};\n"
with open('gb_model.h', 'w') as f:
    f.write(f"#define NT {len(trees)}\n#define NN {off}\n")
    f.write(f"static const double BASE={repr(float(np.ravel(m._baseline_prediction)[0]))};\n")
    f.write(arr('int', 'ROOT', root, str)); f.write(arr('int', 'FI', FI, str))
    f.write(arr('double', 'TH', TH, repr)); f.write(arr('int', 'LE', LE, str)); f.write(arr('int', 'RI', RI, str))
    f.write(arr('unsigned char', 'LF', LF, str)); f.write(arr('double', 'VA', VA, repr))
L = [l.strip() for l in open(f'{D}/test.txt') if l.strip()]
z = np.load(D + '/raw.part.npz'); pos = {k: i for i, k in enumerate(z['ids'])}
np.ascontiguousarray(z['x'][[pos[l] for l in L]].astype(np.uint8)).tofile('test_windows.u8')
m.predict_proba(g['Fte'])[:, 1].astype(np.float64).tofile('test_probs.f64')
print('trees', len(trees), 'nodes', off)
