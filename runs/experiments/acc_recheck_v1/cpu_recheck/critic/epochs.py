"""For every stored engine cell: served epoch, epoch of min val direction BCE per horizon,
val BCE at the served epoch vs ln2, train BCE vs val BCE at epoch 0."""
import csv, json, glob, os, math, sys
root = sys.argv[1]
rows = []
for st in glob.glob(os.path.join(root, '**', 'status.json'), recursive=True):
    d = os.path.dirname(st)
    tl = os.path.join(d, 'training_log.csv')
    if not os.path.exists(tl):
        continue
    try:
        s = json.load(open(st)); r = list(csv.DictReader(open(tl)))
    except Exception:
        continue
    if not r or 'val_dir_loss_h1' not in r[0]:
        continue
    we = s.get('weights_epoch')
    out = {'cell': os.path.relpath(d, root), 'served': we, 'n_ep': len(r)}
    for h in ('h0', 'h1', 'h2'):
        v = [float(x['val_dir_loss_' + h]) for x in r]
        t = [float(x['dir_loss_' + h]) for x in r] if ('dir_loss_' + h) in r[0] else None
        out['minep_' + h] = int(r[v.index(min(v))]['epoch'])
        out['valmin_' + h] = min(v)
        if we is not None:
            idx = [i for i, x in enumerate(r) if int(x['epoch']) == int(we) - 1 or int(x['epoch']) == int(we)]
            # epochs in log are 0-based; weights_epoch is 1-based (assumption printed)
            out['val_at_served0_' + h] = v[int(we) - 1] if 0 < int(we) <= len(v) else None
        out['val_ep0_' + h] = v[0]
        out['train_ep0_' + h] = t[0] if t else None
    rows.append(out)
ln2 = math.log(2)
print('cells', len(rows), 'ln2', round(ln2, 4))
for h in ('h0', 'h1', 'h2'):
    below = sum(1 for o in rows if o['valmin_' + h] < ln2)
    served = [o['val_at_served0_' + h] for o in rows if o.get('val_at_served0_' + h) is not None]
    sb = sum(1 for x in served if x < ln2)
    print(h, 'cells whose BEST val BCE < ln2:', below, '/', len(rows),
          '| served-epoch val BCE < ln2:', sb, '/', len(served),
          '| median val BCE at ep0 %.3f' % sorted(o['val_ep0_' + h] for o in rows)[len(rows) // 2],
          '| median train BCE ep0 %s' % (sorted(o['train_ep0_' + h] for o in rows if o['train_ep0_' + h] is not None)[len(rows) // 2] if rows[0]['train_ep0_' + h] is not None else '-'))
gap = [(o['served'], o['minep_h1'] + 1) for o in rows if o['served']]
print('served epoch (1-based) vs epoch of min val h1 BCE (1-based): served later in',
      sum(1 for a, b in gap if a > b), 'equal', sum(1 for a, b in gap if a == b), 'earlier', sum(1 for a, b in gap if a < b))
for o in sorted(rows, key=lambda o: o['cell'])[:200]:
    print(o['cell'][:70], 'served', o['served'], 'minep', o['minep_h0'] + 1, o['minep_h1'] + 1, o['minep_h2'] + 1,
          'valmin %.3f %.3f %.3f' % (o['valmin_h0'], o['valmin_h1'], o['valmin_h2']),
          'ep0 val %.3f train %s' % (o['val_ep0_h0'], ('%.3f' % o['train_ep0_h0']) if o['train_ep0_h0'] else '-'))
