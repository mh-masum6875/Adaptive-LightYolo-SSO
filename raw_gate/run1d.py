"""Raw-signal learned gate baselines on WSN-FaultBench loc_hard.
Same splits and the same protocol as the band-pooled gate: train on train,
epoch by validation AUROC, threshold tau = s_(k+1) of faulty validation scores,
k = floor(b n_f), release if score < tau, report test rc / rf."""
import numpy as np, csv, json, sys, time, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
D = sys.argv[1]
z = np.load(D + '/raw.part.npz'); ids = list(z['ids']); X = z['x'].astype(np.float32) / 255.0
pos = {k: i for i, k in enumerate(ids)}
faulty = set('w%06d' % int(r['window_id']) for r in csv.DictReader(open(D + '/manifest.csv')))
def load(s):
    L = [l.strip() for l in open(f'{D}/{s}.txt') if l.strip()]
    return X[[pos[l] for l in L]], np.array([l in faulty for l in L], np.float32)
Xtr, ytr = load('train'); Xva, yva = load('val'); Xte, yte = load('test')

def feats(x, mode):
    if mode == 'raw':
        return x
    m = x.mean(-1, keepdims=True); s = np.maximum(x.std(-1, keepdims=True), 2 / 255)
    return np.concatenate([x, (x - m) / s], 1)          # raw + per-window standardised

class CNN(nn.Module):
    def __init__(s, cin, w=32):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(cin, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(),
                            nn.Conv1d(w, 2 * w, 5, padding=2, stride=2), nn.BatchNorm1d(2 * w), nn.ReLU(),
                            nn.Conv1d(2 * w, 2 * w, 3, padding=1, stride=2), nn.BatchNorm1d(2 * w), nn.ReLU())
        s.h = nn.Sequential(nn.Linear(4 * w, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(s, x):
        f = s.f(x); return s.h(torch.cat([f.mean(-1), f.amax(-1)], 1)).squeeze(1)

class MLP(nn.Module):
    def __init__(s, cin):
        super().__init__()
        s.n = nn.Sequential(nn.Flatten(), nn.Linear(cin * 64, 128), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.n(x).squeeze(1)

def flops(model, cin):
    """multiply-accumulates x2 for conv/linear layers"""
    tot = 0; L = 64
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            L = (L + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
            tot += 2 * m.in_channels * m.out_channels * m.kernel_size[0] * L
        elif isinstance(m, nn.Linear):
            tot += 2 * m.in_features * m.out_features
    return tot

def run(arch, mode, seed, b=0.01, epochs=40):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = feats(Xtr, mode), feats(Xva, mode), feats(Xte, mode)
    cin = tr.shape[1]
    net = (CNN if arch == 'cnn' else MLP)(cin)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Ttr, Ytr = torch.tensor(tr), torch.tensor(ytr)
    best = (-1, None, None)
    def score(a):
        net.eval()
        with torch.no_grad(): return torch.sigmoid(net(torch.tensor(a))).numpy()
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Ttr))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]; opt.zero_grad(); lossf(net(Ttr[j]), Ytr[j]).backward(); opt.step()
        sv = score(va); au = roc_auc_score(yva, sv)
        if au > best[0]: best = (au, sv, score(te))
    au_va, sv, st = best
    sf = np.sort(sv[yva == 1]); k = int(np.floor(b * len(sf))); tau = sf[k]
    rel = st < tau
    rc = rel[yte == 0].mean(); rf = rel[yte == 1].mean()
    return dict(arch=arch, mode=mode, seed=seed, auroc_val=au_va, auroc_test=roc_auc_score(yte, st),
                rc=float(rc), rf=float(rf), n_rf=int(rel[yte == 1].sum()),
                params=sum(p.numel() for p in net.parameters()), flops=flops(net, cin))

F_DET = 0.620e9; CL = 0.273; FG = 0.0004   # detector GFLOPs (BN folded), exit share, gate share
def saving_ext(rc, rf, cg, pi):   # external gate in front of the full detector
    q = (1 - pi) * rc + pi * rf; return q - cg
def saving_int(rc, rf, pi):       # internal gate, eq (4)
    cl, cf = CL + FG, 1 + FG; q = (1 - pi) * rc + pi * rf
    return 1 - (q * cl + (1 - q) * cf)

out = []
t0 = time.time()
for arch in ['cnn', 'mlp']:
    for mode in ['raw', 'raw+norm']:
        for seed in [0, 1, 2]:
            r = run(arch, mode, seed); out.append(r)
            print(f"{arch:4s} {mode:9s} s{seed} AUROCval {r['auroc_val']:.3f} test {r['auroc_test']:.3f} "
                  f"rc {100*r['rc']:.1f}% rf {100*r['rf']:.2f}% ({r['n_rf']}) flops {r['flops']/1e6:.2f}M "
                  f"[{time.time()-t0:.0f}s]", flush=True)
summ = {}
for arch in ['cnn', 'mlp']:
    for mode in ['raw', 'raw+norm']:
        R = [r for r in out if r['arch'] == arch and r['mode'] == mode]
        cg = R[0]['flops'] / F_DET
        g = lambda k: (float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R], ddof=1)))
        s = dict(auroc_val=g('auroc_val'), auroc_test=g('auroc_test'), rc=g('rc'), rf=g('rf'),
                 params=R[0]['params'], flops=R[0]['flops'], cost_share=cg,
                 saving45=saving_ext(g('rc')[0], g('rf')[0], cg, 0.45),
                 saving10=saving_ext(g('rc')[0], g('rf')[0], cg, 0.10),
                 saving01=saving_ext(g('rc')[0], g('rf')[0], cg, 0.01))
        summ[f'{arch}|{mode}'] = s
        print(arch, mode, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}))
print('proposed internal gate eq(4):', {p: round(saving_int(0.493, 0.0092, p), 4) for p in [0.45, 0.10, 0.01]})
json.dump(dict(runs=out, summary=summ), open(sys.argv[2], 'w'), indent=1)
