import os
import numpy as np, sys, runpy, json
D = os.environ.get('P3_RAW_DIR', 'raw_data')   # folder written by extract.py (raw.part.npz, manifest.csv, splits)
sys.argv=['x',D,'/dev/null']
g=runpy.run_path('rungb.py')   # reruns 3 identical seeds; reuse its objects
from sklearn.ensemble import HistGradientBoostingClassifier
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,random_state=0,early_stopping=False).fit(g['Ftr'],g['ytr'])
st=m.predict_proba(g['Fte'])[:,1]; yte=g['yte']
L=[l.strip() for l in open(D+'/test.txt') if l.strip()]
gb=dict(zip(L,st))
z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'revision_loc_hard_export_python_scores.npz'))
ours=dict(zip(z['ids'].tolist(),z['p'])); yo=dict(zip(z['ids'].tolist(),z['y']))
ids=[i for i in L if i in ours]; print('matched',len(ids))
y=np.array([yo[i] for i in ids]).astype(bool); assert (y==np.array([i in g['faulty'] for i in ids])).all()
S={'ours':np.array([ours[i] for i in ids]),'gb':np.array([gb[i] for i in ids])}
from sklearn.metrics import roc_auc_score
for k,s in S.items():
    sf=np.sort(s[y]); out=[]
    for kk in [0,3,6,13]:   # allow kk faulty test windows below threshold
        t=sf[kk]; out.append((kk, round(100*kk/y.sum(),2), round(100*(s[~y]<t).mean(),1)))
    print(k,'AUROC',round(roc_auc_score(y,s),4),'(allowed faulty, rf%, rc%)',out)
# which faulty windows score lowest for each
import csv
man={}
for r in csv.DictReader(open(D+'/manifest.csv')): man.setdefault('w%06d'%int(r['window_id']),[]).append(r['fault_type']+'@'+r['modality'])
for k,s in S.items():
    o=np.argsort(np.where(y,s,9))[:8]; print(k,'lowest faulty:',[ (ids[i],man[ids[i]]) for i in o])
