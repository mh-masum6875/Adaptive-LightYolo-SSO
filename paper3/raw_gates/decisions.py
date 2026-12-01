import os
import sys, json, numpy as np
D = os.environ.get('P3_RAW_DIR', 'raw_data')   # folder written by extract.py (raw.part.npz, manifest.csv, splits)
sys.argv=['x',D,'/dev/null']
import lib1d
from sklearn.ensemble import HistGradientBoostingClassifier
L=[l.strip() for l in open(D+'/test.txt') if l.strip()]
dec={'test_ids_order':'ids listed are the released test windows','cnn':{},'gb':{}}
for s in [0,1,2]:
    r=lib1d.run('cnn','raw+norm',s); rel=lib1d.LAST_REL
    dec['cnn'][str(s)]=[L[i] for i in np.where(rel)[0]]
    print('cnn seed',s,'rc',round(r['rc']*100,1),'rf',round(r['rf']*100,2), flush=True)
import runpy
g=runpy.run_path('rungb.py', run_name='x')
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,random_state=0,early_stopping=False).fit(g['Ftr'],g['ytr'])
sv=m.predict_proba(g['Fva'])[:,1]; st=m.predict_proba(g['Fte'])[:,1]
tau=np.sort(sv[g['yva']])[int(np.floor(0.01*g['yva'].sum()))]
rel=st<tau; dec['gb']['0']=[L[i] for i in np.where(rel)[0]]
print('gb rc',round(100*rel[~g['yte']].mean(),1),'rf',round(100*rel[g['yte']].mean(),2))
json.dump(dec,open('rawgate_released_test_ids.json','w'))
