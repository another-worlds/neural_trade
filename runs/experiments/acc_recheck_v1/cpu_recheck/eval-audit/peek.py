import numpy as np, sys
z=np.load(sys.argv[1], allow_pickle=False)
for k in z.files:
    a=z[k]; print(k, a.shape, a.dtype, (a[:3] if a.ndim else a))
