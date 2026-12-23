"""A stand-in TensorFlow for tests that train nothing (NT-091 local checks while the memory gate refuses TF)."""
import importlib.machinery as _m
import sys
import types


class _Fake(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {}) if name[:1].isupper() else _Fake(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and callable(a[0]) and not k else (lambda f: f)


sys.modules["tensorflow"] = _Fake("tensorflow")
sys.modules["tensorflow"].__spec__ = _m.ModuleSpec("tensorflow", None)
