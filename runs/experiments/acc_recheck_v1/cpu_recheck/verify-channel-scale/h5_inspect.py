import sys
import h5py

p = sys.argv[1]
with h5py.File(p, "r") as f:
    print("attrs", list(f.attrs.keys()))
    names = [n.decode() if isinstance(n, bytes) else n for n in f.attrs.get("layer_names", [])]
    print("n layer groups", len(names))
    print(names)
    def show(name, obj):
        if isinstance(obj, h5py.Dataset) and ("learnable" in name or "meta_adjust" in name):
            print(name, obj.shape)
    f.visititems(show)
