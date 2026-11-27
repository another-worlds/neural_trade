import json, glob, os, sys
root = sys.argv[1]
print('cell  epochs  nonfinite  clip_main  clip_ind  max_gnorm  (per epoch: steps/epoch unknown; values summed over epochs)')
tot = {'nf': 0, 'cm': 0, 'ci': 0, 'cells': 0}
for f in sorted(glob.glob(os.path.join(root, '**', 'metrics.jsonl'), recursive=True)):
    rows = []
    for line in open(f, encoding='utf-8'):
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    rows = [r for r in rows if 'epoch' in r and 'grad_global_norm' in r]
    if not rows:
        continue
    nf = sum(r.get('nonfinite_grad_steps', 0) or 0 for r in rows)
    cm = sum(r.get('grad_clip_steps_main', 0) or 0 for r in rows)
    ci = sum(r.get('grad_clip_steps_indicator', 0) or 0 for r in rows)
    mg = max(r.get('grad_global_norm', 0) or 0 for r in rows)
    tot['nf'] += nf; tot['cm'] += cm; tot['ci'] += ci; tot['cells'] += 1
    if nf or cm > 20 or ci > 20:
        print(os.path.relpath(os.path.dirname(f), root)[:70], len(rows), nf, cm, ci, round(mg, 1))
print('totals', tot)
