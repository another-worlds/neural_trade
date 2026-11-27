"""Per stored cell: the model's delta metrics (raw / served) and the shrink beta if recorded,
plus breakeven cost per trade, direction_signal states."""
import json, glob, os, sys, re
root = sys.argv[1]
rows = []
for rp in glob.glob(os.path.join(root, '**', 'result.json'), recursive=True):
    try:
        r = json.load(open(rp))
    except Exception:
        continue
    sc = r.get('scores', {})
    flat = {}
    def walk(o, p=''):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, p + '/' + k)
        else:
            flat[p] = o
    walk(sc)
    rows.append((os.path.relpath(os.path.dirname(rp), root), flat))
if not rows:
    print('none'); sys.exit()
# discover model-level delta keys
keys = sorted({k for _, f in rows for k in f if '/delta/' in k and '/baseline/' not in k})
print('model delta keys sample:', keys[:30])
bkeys = sorted({k for _, f in rows for k in f if 'beta' in k.lower() or 'shrink' in k.lower() or 'signal' in k.lower() or 'temperature' in k.lower()})
print('beta/temp keys:', bkeys[:30])
for cell, f in sorted(rows)[:400]:
    out = []
    for h in ('h0', 'h1', 'h2'):
        for m in ('corr', 'ev', 'skill_vs_zero'):
            for pre in ('', 'raw_', 'served_'):
                k = '/%s/delta/%s%s' % (h, pre, m)
                if k in f:
                    out.append('%s.%s%s=%.3f' % (h, pre, m, f[k]) if isinstance(f[k], (int, float)) and f[k] is not None else '%s.%s%s=%s' % (h, pre, m, f[k]))
    be = f.get('/backtest/breakeven_cost_bps')
    out.append('be_bps=%s' % (('%.2f' % be) if isinstance(be, (int, float)) else be))
    for k in bkeys:
        if k in f:
            out.append('%s=%s' % (k.split('/', 1)[1], f[k]))
    print(cell[:60], ' '.join(out))
