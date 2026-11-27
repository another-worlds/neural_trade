import json, glob, os, re, statistics as st
root = 'D:/Разобрать/nt/neural_trade/runs/scenarios'
cells = {}
for sc in ('capacity_v1', 'acc_recheck_seeds'):
    for rp in glob.glob(os.path.join(root, sc, '*control__f-*__s*', 'result.json')):
        m = re.search(r'control__f-(\d+)__s(\d+)', rp)
        r = json.load(open(rp)).get('scores', {})
        try:
            a = [r.get(h + '/direction/auc', r.get(h, {}).get('direction', {}).get('auc') if isinstance(r.get(h), dict) else None) for h in ('h0', 'h1', 'h2')]
            lr = [r.get('baseline/logreg_lags/' + h + '/direction/auc') or r['baseline']['logreg_lags'][h]['direction']['auc'] for h in ('h0', 'h1', 'h2')]
        except Exception:
            continue
        cells[(int(m.group(1)), int(m.group(2)))] = (a, lr)
for f in sorted({k[0] for k in cells}):
    rows = sorted((s, v) for (ff, s), v in cells.items() if ff == f)
    print('fold -%d' % f, ' | '.join('s%d h0 %.3f h1 %.3f h2 %.3f (lr h1 %.3f)' % (s, a[0], a[1], a[2], lr[1]) for s, (a, lr) in rows))
sds = []
for f in sorted({k[0] for k in cells}):
    vals = [v[0][1] for (ff, s), v in cells.items() if ff == f]
    if len(vals) >= 2:
        sds.append(st.stdev(vals))
        print('fold -%d h1 seed sd %.4f over %d seeds' % (f, st.stdev(vals), len(vals)))
if sds:
    print('pooled within-fold seed sd (h1): %.4f' % (sum(s * s for s in sds) / len(sds)) ** 0.5)
