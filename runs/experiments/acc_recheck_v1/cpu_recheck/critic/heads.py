"""For every predictions_oos.npz found: AUC of direction head, of the raw price head (delta_raw),
of the Gaussian readout sign, of -ret15 (from last_close history in-block is not available, so skip),
beta (delta_scale), direction_signal, cross-horizon rank correlation of P(up), raw-delta vs P(up)
rank correlation, logit spread (std of logit) and mean P(up) vs up-rate."""
import glob, os, sys
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

root = sys.argv[1]
for f in sorted(glob.glob(os.path.join(root, '**', 'predictions_oos.npz'), recursive=True)):
    z = np.load(f, allow_pickle=True)
    H = [str(h) for h in z['horizons']]
    y = z['y']; lc = z['last_close']
    out = []
    P = {}
    for i, h in enumerate(H):
        ret = y[:, i] / lc
        m = np.abs(ret) > 5e-4
        lab = (ret > 0).astype(int)
        p = z['direction_prob__' + h]; P[h] = p
        dr = z['delta_raw__' + h] if ('delta_raw__' + h) in z.files else None
        auc_p = roc_auc_score(lab[m], p[m])
        auc_d = roc_auc_score(lab[m], dr[m]) if dr is not None and np.std(dr) > 0 else float('nan')
        rho = spearmanr(p, dr).correlation if dr is not None and np.std(dr) > 0 else float('nan')
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        beta = float(z['delta_scale__' + h]) if ('delta_scale__' + h) in z.files else float('nan')
        sig = str(z['direction_signal__' + h]) if ('direction_signal__' + h) in z.files else '-'
        pc = z['direction_prob_calibrated__' + h]
        out.append('%s aucP %.3f aucDraw %.3f rho(P,Draw) %+.2f meanP %.3f up %.3f sdlogit %.2f beta %.3f sig %s sdPcal %.4f' % (
            h, auc_p, auc_d, rho, p.mean(), lab[m].mean(), lg.std(), beta, sig, pc.std()))
    cross = []
    for a, b in ((H[0], H[1]), (H[1], H[2]), (H[0], H[2])):
        cross.append('%s-%s %.2f' % (a, b, spearmanr(P[a], P[b]).correlation))
    print(os.path.relpath(f, root)[:80])
    for o in out:
        print('   ', o)
    print('    cross-horizon Spearman of P(up):', ', '.join(cross))
