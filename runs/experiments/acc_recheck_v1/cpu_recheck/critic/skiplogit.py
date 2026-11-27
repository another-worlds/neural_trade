"""Decompose the served direction logit of one stored cell into the DIRECTION_SKIP part (computed
from the raw close window, the cell's pred_scale and the skip kernel in weights.h5) and the rest
(the deep tower), and score each part's AUC on the OOS and cal blocks."""
import sys, glob, os, json
import numpy as np, pandas as pd, h5py
from sklearn.metrics import roc_auc_score

cell = sys.argv[1]
csv = sys.argv[2]
SKIP_LAGS = (1, 5, 10, 15, 20, 30)
df = pd.read_csv(csv, usecols=lambda c: c.lower() in ('close',))
close = df.iloc[:, 0].to_numpy(np.float64)

kern = {}
with h5py.File(os.path.join(cell, 'weights.h5'), 'r') as h:
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and '_skip' in name and 'kernel' in name:
            kern.setdefault(name.split('/')[-2], np.array(obj).reshape(-1))
    h.visititems(visit)

def feats(Xn):
    last = Xn[:, -1:]
    cols = [last - Xn[:, -1 - k:-k] for k in SKIP_LAGS] + [last - Xn[:, :1]]
    vol = np.std(Xn[:, 1:] - Xn[:, :-1], axis=1, ddof=0, keepdims=True)
    return np.concatenate(cols + [np.log(vol + 1e-6)], axis=1)

for blk in ('cal', 'oos'):
    z = np.load(os.path.join(cell, 'predictions_%s.npz' % blk), allow_pickle=True)
    a = np.asarray(z['extra__anchor_bar'], int)
    lc = z['last_close']
    off = 0
    if np.max(np.abs(close[a] - lc)) > 1e-3:
        # try to find an offset
        for o in range(-200, 201):
            if np.max(np.abs(close[a + o] - lc)) < 1e-3:
                off = o; break
        else:
            print('cannot align anchors'); sys.exit(1)
    a = a + off
    W = close[a[:, None] + np.arange(-59, 1)]
    scale = float(z['pred_scale'])
    Xn = ((W - lc[:, None]) / scale).astype(np.float32)
    F = feats(Xn)
    print('block', blk, 'n', len(a), 'pred_scale %.3f' % scale, 'feature sd', ' '.join('%.2f' % s for s in F.std(0)), 'logvol mean %.2f' % F[:, -1].mean())
    for i, h in enumerate([str(x) for x in z['horizons']]):
        y = z['y'][:, i] / lc
        m = np.abs(y) > 5e-4
        lab = (y > 0).astype(int)
        p = np.clip(z['direction_prob__' + h], 1e-7, 1 - 1e-7)
        logit = np.log(p / (1 - p))
        k = kern.get('direction_%s_skip' % h)
        s = F @ k
        t = logit - s
        neg_r15 = -F[:, 3]
        print('  %s AUC total %.3f | skip part %.3f (sd %.2f, mean %+.2f) | deep part %.3f (sd %.2f) | -ret15 %.3f | corr(skip,deep) %+.2f' % (
            h, roc_auc_score(lab[m], logit[m]), roc_auc_score(lab[m], s[m]), s.std(), s.mean(),
            roc_auc_score(lab[m], t[m]), t.std(), roc_auc_score(lab[m], neg_r15[m]), np.corrcoef(s, t)[0, 1]))
