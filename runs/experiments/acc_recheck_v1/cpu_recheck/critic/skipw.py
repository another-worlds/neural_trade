"""Read the DIRECTION_SKIP kernels (8 weights: ret lags 1,5,10,15,20,30, whole window, log vol)
and the tower logit kernel norm from stored weights.h5 files."""
import glob, sys
import h5py
import numpy as np

paths = sys.argv[1:]
for p in paths:
    for f in sorted(glob.glob(p)):
        with h5py.File(f, 'r') as h:
            found = {}
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and ('_skip' in name or '_logit' in name) and 'kernel' in name:
                    found[name] = np.array(obj)
                if isinstance(obj, h5py.Dataset) and '_logit' in name and 'bias' in name:
                    found[name] = np.array(obj)
            h.visititems(visit)
        print(f.split('scenarios')[-1][:90])
        for k in sorted(found):
            v = found[k].reshape(-1)
            if '_skip' in k:
                print('   %-45s %s' % (k.split('/')[-2], ' '.join('%+.3f' % x for x in v)))
            elif 'kernel' in k:
                print('   %-45s tower kernel L2 %.3f' % (k.split('/')[-2], np.linalg.norm(v)))
            else:
                print('   %-45s bias %s' % (k.split('/')[-2], ' '.join('%+.3f' % x for x in v)))
