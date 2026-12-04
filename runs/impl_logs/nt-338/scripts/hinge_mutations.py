"""NT-338 criterion 2: the code stops reading a hinge knob; what does the census say? Run against the base tree and the
new one (PYTHONPATH). The tests' tiny close-only config; each mutation alone, the census of the four hinge knobs in
this process. Usage: python hinge_mutations.py <tag>
"""
import sys

import neural_trade  # noqa: F401
import neural_trade.losses.functions as lf
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf
from neural_trade.training.custom_model import CustomTrainModel

sys.path.insert(0, "D:/Разобрать/nt/nt_338")
from tests.conftest import PRE_D073  # noqa: E402

HINGES = ["LAMBDA_VAC", "LAMBDA_IFE", "RHO_MAX", "LAMBDA_CASIMIR"]


def tiny():
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
    cfg.INPUT_SERIES = ["close"]
    for k, v in PRE_D073.items():
        setattr(cfg, k, v)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS, cfg.MACD_SETTINGS, cfg.RSI_PERIODS, cfg.BB_PERIODS = [5], [{"fast": 12, "slow": 26, "signal": 9}], [14], [20]
    cfg.validate()
    return cfg


real_vac, real_ife, real_init = lf.vacuum_bandwidth_loss, lf.information_flow_entropy_loss, CustomTrainModel.__init__


def restore():
    lf.vacuum_bandwidth_loss, lf.information_flow_entropy_loss = real_vac, real_ife
    CustomTrainModel.__init__ = real_init


def weight_fixed(key):
    def init(self, *a, **k):
        real_init(self, *a, **k)
        self._lambda_vars[key].assign(0.1)
    CustomTrainModel.__init__ = init


mutations = {
    "none": lambda: None,
    "LAMBDA_VAC": lambda: setattr(lf, "vacuum_bandwidth_loss",
                                  lambda model, *p, lambda_vac=None: real_vac(model, *p, lambda_vac=1.0)),
    "RHO_MAX": lambda: setattr(lf, "information_flow_entropy_loss",
                               lambda model, *p, rho_max=None: real_ife(model, *p, rho_max=0.95)),
    "LAMBDA_IFE": lambda: weight_fixed("ife"),
    "LAMBDA_CASIMIR": lambda: weight_fixed("casimir"),
}
tag = sys.argv[1]
print(f"[{tag}] {pf.__file__}")
for dead, apply in mutations.items():
    restore()
    apply()
    res = pf.census(tiny(), fields=HINGES)
    statuses = {n: f"{r['status']}{'@' + r['stage'] if r.get('stage') else ''}" for n, r in res["fields"].items()}
    findings = [(f["kind"], f["field"]) for f in res["findings"]]
    caught = any(f[1] == dead for f in findings) if dead != "none" else None
    print(f"[{tag}] dead={dead:15s} caught={caught!s:5s} findings={findings} rows={statuses}", flush=True)
restore()
