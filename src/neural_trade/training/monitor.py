"""Detectors during training: the machine watches the signals a run already logs (NT-327, D-074).

:class:`TrainingMonitor` is a Keras callback. It only DETECTS, RECORDS and, on a hard alarm, STOPS the run
(raises :class:`HardAlarmError` naming the detector). It never changes the learning rate, rolls back or touches the
model: what an autopilot may do on its own is an open owner question (STATUS question F).

Two cadences, none inside the compiled step:

* every ``every_steps`` batches (``on_train_batch_end``): the loss of the last ``every_steps`` batches, recovered
  from Keras's running epoch mean, goes to the step detectors (``loss_spike``, ``divergence``). Only the scalar
  ``loss`` is read, so no extra per-batch device sync is forced;
* at each epoch end: the epoch logs (the same dict ``telemetry.epoch_logger`` writes to ``metrics.jsonl``: losses
  per term, NT-037's gradient norms, clip counts, term contributions, dead-zone counters, loss weights, learned
  periods) plus a few cheap OUTPUT statistics from one forward pass over a fixed probe batch of at most
  ``probe_samples`` validation windows (the spread of P(up), the size of sigma against the target's spread, the
  saturation of the Bi-GRU output), go to the epoch detectors.

Every threshold, every severity and the cadence live in a frozen, pre-registered file (D-064's rule: it is calibrated
once and never tuned afterwards). ``Config.MONITOR_THRESHOLDS`` chooses it (NT-333, D-081): a version of
:data:`THRESHOLDS_FILES` (``v2`` by default; a stored config without the key reads as ``v1``) or the path of another
frozen file. The run directory's ``monitor.json`` records the file, its version and its sha256.

A file may also name LAYOUTS (NT-357; v3 does): each is the Config keys that fix the data, its blocks, the window,
the horizons, the batch and the shuffling (:func:`match_layout`), and a detector may carry a threshold per layout
(``layout_thresholds``). At ``on_train_begin`` the callback matches the run's Config against the file's layouts; a
detector then uses its layout's threshold, or its top-level ``threshold`` when the run is on no listed layout or the
detector has no entry for it. ``monitor.json`` records the layout (``null`` for none). A file without layouts (v1, v2)
behaves exactly as before. Why: the healthy level of the overfitting detectors is a property of the layout (healthy
runs on the Binance timed layout overfit hard in their early-stopping patience epochs, on the reference layout they
barely do), so one value cannot be both quiet on one and able to fire on the other.

The two gradient-share detectors take an optional gate on the learning rate (NT-426, for NT-421's v6): with the param
``min_lr_sum`` above 0, ``grad_share_low`` and ``grad_share_high`` judge an epoch only when the main optimizer's summed
learning rate before it, the sum over the earlier epoch rows of ``lr_used`` x ``n_steps`` (:func:`_lr_clock`), is at
least the param. Absent or 0 (every file up to v5) they judge every probed epoch, as before. Why: the deep direction
logit's kernel starts at zero (``DIRECTION_DEEP_ZERO_INIT``, D-073) and grows with the summed learning rate, so the
direction term's gradient share is near 0 in the first epochs of every healthy run (NT-356), and neither a threshold nor
an epoch index can say when that transient is over at another learning rate or ``PROBE_EVERY``. The live epoch row
carries both keys: ``n_steps`` is this callback's own count, and ``lr_used`` comes from ``trainer.LearningRateInEffect``,
which ``train_and_evaluate`` puts first among the callbacks; a stored ``metrics.jsonl`` row has both too. Without them
(a monitor in a loop without ``LearningRateInEffect``) a gated detector records itself as skipped and names the key.

The two overfitting detectors take an optional param ``grace_epochs`` (NT-382): with it, ``gap_growth`` and
``val_far_below_baseline`` leave out the early-stopping patience epochs, whose weights are never served (D-011) and in
which healthy runs overfit (NT-370). A run's judged epochs are then every epoch up to the epoch it serves (the best
``val_loss`` epoch with the default callbacks; :func:`served_epoch_rule` is the one place that rule lives), none of the
next ``grace_epochs``, and every later epoch, which exists only when early stopping waits longer than that (NT-357's
overfit check). Live, an epoch is judged as soon as that is known: at once when it is the best so far or more than
``grace_epochs`` after the best so far; otherwise when a later epoch becomes the best (the alarm then names the epoch).
Absent (every file up to v6) every evaluated epoch is judged, as before (:func:`judged_epochs`, :func:`_judged`).

The mode of one run is ``Config.MONITOR_MODE`` (NT-334): ``on`` (default) as above; ``soft`` runs the same detectors
and records every alarm, but a hard alarm is written with severity ``soft`` (its detail says it was hard) and never
stops the run; ``off`` builds no monitor (:func:`build_monitor` returns ``None``), so the run has no callback and no
cost. ``monitor.json`` and ``status.json`` record the mode (``mode``, ``monitor_mode``).
The detector functions below are pure (no TensorFlow): ``scripts/calibrate_monitor.py`` replays stored
``metrics.jsonl`` files through the very same code.

The GRU "gate" detector reads the Bi-GRU's output (bounded by tanh), the fraction of units with |h| above a
bound: a saturated gate holds its cell at +-1, which the output shows; the gates themselves are not exposed by
Keras's fused layer.

Two small files feed the live training panel (NT-328, ``notebook/live_panel.py``), both written at the cadences
above and nothing else: ``steps.jsonl`` (one line per ``every_steps`` batches: the window loss) and ``probe.jsonl``
(one line per epoch: the probe's statistics and histograms of P(up) and sigma). Telemetry: a failed write is
logged and never stops the run. The probe pass runs when the epoch's validation pass ends (``on_test_end``, NT-429),
so it reads the weights the epoch trained even at the epoch where EarlyStopping restores the best ones.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import tensorflow as tf
import yaml

from neural_trade.core.config import MONITOR_THRESHOLDS_FILES, monitor_thresholds_file
from neural_trade.telemetry.alarms import HARD, SKIPPED, SOFT, Alarm, AlarmLog

_log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: ``Config.MONITOR_THRESHOLDS``'s default (D-081). A stored config without the key reads as ``v1``
#: (``core.config.STORED_CONFIG_FILL``): every run before NT-333 was watched with v1.
DEFAULT_THRESHOLDS = "v2"
#: The frozen thresholds files by version (``core.config.MONITOR_THRESHOLDS_FILES`` names them).
THRESHOLDS_FILES: Dict[str, Path] = {v: monitor_thresholds_file(v) for v in MONITOR_THRESHOLDS_FILES}
#: The sha256 each version was frozen with (LF-normalised bytes), as recorded by its calibration
#: (``runs/impl_logs/nt-327/thresholds_v1.sha256``, ``runs/experiments/monitor_v2/thresholds_v2.sha256``; pinned by
#: tests/test_training_monitor.py). Bytes that differ are not that version: :func:`load_thresholds` warns, and the
#: run records no version for them.
FROZEN_SHA256 = {"v1": "98abc36410c1e44ac0445a632d16ec663fde154340aaff3214fd2d5552d6cd5a",
                 "v2": "325fb15963c7640ce57274ca0bb65d0b1fea2d8332893e561d81a8662e73b078",
                 # NT-357: v2 plus per-layout thresholds for gap_growth and val_far_below_baseline
                 # (runs/impl_logs/nt-357/thresholds_v3.sha256)
                 "v3": "4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d"}
#: The default file
THRESHOLDS_FILE = THRESHOLDS_FILES[DEFAULT_THRESHOLDS]
#: ``val_far_below_baseline`` on each version's healthy calibration runs, in nats above the base-rate BCE: the median
#: over every evaluated epoch (a typical epoch) and the median over runs of each run's worst epoch (the per-run
#: statistic the calibration ranks). v1: the 157 of NT-327's 166 healthy stored runs on which the detector is
#: evaluated (tests/fixtures/monitor_healthy_runs.jsonl.gz); v2: the 18 cells of
#: runs/experiments/monitor_v2/calibration/healthy.json. tests/test_training_monitor.py recomputes both numbers from
#: those runs and the per-run one from each calibration's calibration_thresholds.json. A file not listed here has no
#: recorded levels, and the alarm's cause says so.
VAL_BASELINE_HEALTHY = {"v1": (0.0620, 0.1925), "v2": (0.0330, 0.2912)}
#: The same two levels for a file with layouts, per (version, layout): the calibration runs of that layout (NT-357,
#: v3: reference = the 44 of the layout's 54 healthy stored runs that evaluate the detector; binance_timed = v2's 18
#: cells, so v2's levels). A run on no listed layout has no recorded levels, and the alarm's cause says so.
VAL_BASELINE_HEALTHY_BY_LAYOUT = {("v3", "reference"): (0.0201, 0.0348), ("v3", "binance_timed"): (0.0330, 0.2912)}
_EPS = 1e-12
#: Config.MONITOR_MODE values (NT-334): "on" (hard alarms stop the run), "soft" (none does), "off" (no monitor)
MONITOR_MODES = ("on", "soft", "off")
DEFAULT_MONITOR_MODE = "on"
STEPS_FILE = "steps.jsonl"
PROBE_FILE = "probe.jsonl"
P_UP_EDGES = [round(i / 20, 2) for i in range(21)]                       # 20 bins on [0, 1]
LOG10_SIGMA_EDGES = [round(-2 + i * 0.1, 1) for i in range(31)]           # log10(sigma / the target's spread)


class HardAlarmError(RuntimeError):
    """A hard alarm stopped the run; ``detector`` names it, ``alarm`` is the record written to alarms.jsonl."""

    def __init__(self, message: str, detector: str = "", alarm: Optional[Alarm] = None):
        super().__init__(message)
        self.detector = detector
        self.alarm = alarm


# --------------------------------------------------------------------------- thresholds file
@dataclass(frozen=True)
class Thresholds:
    data: Dict[str, Any]
    sha256: str
    path: Optional[str] = None
    #: the frozen version (a key of FROZEN_SHA256) whose sha256 these bytes have; None for any other file or set
    version: Optional[str] = None

    @property
    def file(self) -> Optional[str]:
        """The file relative to the project root (``configs/monitor_thresholds_v2.yaml``) when it lies inside it, else
        its full path, with forward slashes either way; None for a set built in memory."""
        if not self.path:
            return None
        p = Path(self.path)
        try:
            return p.resolve().relative_to(_PROJECT_ROOT).as_posix()
        except (ValueError, OSError):
            return p.as_posix()

    @property
    def enabled(self) -> bool:
        return bool(self.data.get("enabled", True))

    @property
    def every_steps(self) -> int:
        return max(1, int(self.data.get("every_steps", 10)))

    @property
    def probe_samples(self) -> int:
        return max(0, int(self.data.get("probe_samples", 256)))

    @property
    def max_alarms_per_detector(self) -> int:
        return max(1, int(self.data.get("max_alarms_per_detector", 5)))

    @property
    def layouts(self) -> Dict[str, Dict[str, Any]]:
        """The file's layouts (NT-357): name -> the Config keys and values that define it, in file order; {} for a
        file without them (v1, v2)."""
        return {str(k): dict(v or {}) for k, v in (self.data.get("layouts") or {}).items()}

    def spec(self, name: str, *, layout: Optional[str] = None) -> Dict[str, Any]:
        """Detector ``name``'s entry. With ``layout``, its ``threshold`` is that layout's value when the detector has
        one (``layout_thresholds``), else the top-level value; without, the entry as written."""
        s = dict((self.data.get("detectors") or {}).get(name) or {})
        if layout is not None:
            by_layout = s.get("layout_thresholds") or {}
            if layout in by_layout and by_layout[layout] is not None:
                s["threshold"] = by_layout[layout]
        return s

    def has_layout_threshold(self, name: str, layout: Optional[str]) -> bool:
        """Whether detector ``name``'s threshold on ``layout`` is that layout's own value (not the top-level one)."""
        by_layout = self.spec(name).get("layout_thresholds") or {}
        return layout is not None and by_layout.get(layout) is not None


def load_thresholds(path=None) -> Thresholds:
    """A thresholds file with the sha256 of its bytes. ``path``: a version (``"v1"``, ``"v2"``), the path of a file
    (:func:`neural_trade.core.config.monitor_thresholds_file` resolves a relative one), or None for the default
    (:data:`DEFAULT_THRESHOLDS`). The result's ``version`` is the frozen version whose sha256 the bytes have (else
    None); a version whose file no longer has its frozen bytes is loaded with a warning (D-064: it must not change).
    A file with a malformed ``min_lr_sum`` or ``grace_epochs`` is refused here (:func:`check_params`, NT-431)."""
    spec = DEFAULT_THRESHOLDS if path is None else path
    p = monitor_thresholds_file(spec)
    raw = p.read_bytes().replace(b"\r\n", b"\n")      # the same checksum on a CRLF checkout
    sha = hashlib.sha256(raw).hexdigest()
    version = next((v for v, s in FROZEN_SHA256.items() if s == sha), None)
    if isinstance(spec, str) and spec in FROZEN_SHA256 and version != spec:
        _log.warning("monitor thresholds %s (%s) have sha256 %s, not the frozen %s: the file changed after it was "
                     "frozen (D-064)", spec, p, sha, FROZEN_SHA256[spec])
    data = yaml.safe_load(raw.decode("utf-8")) or {}
    check_params(data, where=str(p))
    return Thresholds(data=data, sha256=sha, path=str(p.resolve()), version=version)


def check_params(data: Mapping[str, Any], *, where: str = "the thresholds") -> None:
    """Refuse a thresholds file whose optional detector params are malformed, when it loads, before any training
    (NT-431): ``min_lr_sum`` on any detector that carries it (NT-426; read by :func:`_min_lr_sum`) and ``grace_epochs``
    (NT-382; :func:`_grace_epochs`). Each detector's own function raises the same ``ValueError`` when it reads the param;
    this reads them all at once, so a frozen file with a defect is refused before the first step rather than at the
    first epoch that reaches the param. Raises ``ValueError`` naming the file, the detector and the param."""
    for name, s in ((data or {}).get("detectors") or {}).items():
        params = (s or {}).get("params") if isinstance(s, Mapping) else None
        if not isinstance(params, Mapping):
            continue
        for key, read in (("min_lr_sum", _min_lr_sum), ("grace_epochs", _grace_epochs)):
            if key in params:
                try:
                    read(params)
                except ValueError as exc:
                    raise ValueError(f"{where}: detector {name}: {exc}") from None


# --------------------------------------------------------------------------- layouts (NT-357)
def _file_name(value) -> str:
    return re.split(r"[\\/]", str(value))[-1]


def _same_value(key: str, want, got) -> bool:
    """One layout key: ``CSV_PATH`` by file name (a run names the file relative to a notebook, a checkout or a data
    folder); None only as None; numbers by value (43200 equals 43200.0); lists element by element; else equality."""
    if key == "CSV_PATH":
        return want is not None and got is not None and _file_name(got) == _file_name(want)
    if want is None or got is None:
        return want is None and got is None
    if isinstance(want, bool) or isinstance(got, bool):
        return isinstance(want, bool) and isinstance(got, bool) and want == got
    if isinstance(want, (int, float)):
        if not isinstance(got, (int, float, np.integer, np.floating)):
            return False
        return math.isclose(float(want), float(got), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(want, (list, tuple)):
        return (isinstance(got, (list, tuple)) and len(want) == len(got)
                and all(_same_value("", a, b) for a, b in zip(want, got)))
    return want == got


def match_layout(layouts: Mapping[str, Mapping[str, Any]], config) -> Optional[str]:
    """The first of a thresholds file's ``layouts`` whose every key equals ``config``'s value (a Config, or a mapping
    such as a stored config.yaml read as a dict; a key it lacks reads as None), compared by :func:`_same_value`. None
    when nothing matches, when there are no layouts or no config, or for a layout with no keys."""
    if not layouts or config is None:
        return None
    if isinstance(config, Mapping):
        value_of = config.get
    else:
        def value_of(key):
            return getattr(config, key, None)
    for name, keys in layouts.items():
        if keys and all(_same_value(str(k), v, value_of(str(k))) for k, v in keys.items()):
            return str(name)
    return None


# --------------------------------------------------------------------------- detectors (pure)
class Skip(str):
    """Returned by an epoch detector that cannot be evaluated on this run; the text says why."""


Evaluator = Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any], Mapping[str, Any]], Any]


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _horizons(row: Mapping[str, Any], pattern: str) -> List[int]:
    rx = re.compile(pattern)
    return sorted({int(m.group(1)) for k in row if (m := rx.fullmatch(str(k)))})


def _entropy(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def _loss_flat(h, p, ctx):
    n = int(p.get("epochs", 3))
    if len(h) != n:                       # evaluated once, when the run reaches that many epochs
        return None
    l0, lk = _num(h[0].get("loss")), _num(h[-1].get("loss"))
    if l0 is None or lk is None:
        return None
    return (l0 - lk) / max(abs(l0), _EPS), f"train loss {l0:.4g} -> {lk:.4g} over {n} epochs"


def _loss_growth(h, p, ctx):
    cur = _num(h[-1].get("loss"))
    prev = [x for x in (_num(r.get("loss")) for r in h[:-1]) if x is not None]
    if cur is None or not prev or min(prev) <= _EPS:
        return None
    return cur / min(prev), f"epoch train loss {cur:.4g} against the best earlier {min(prev):.4g}"


def _oscillation(h, p, ctx):
    w = int(p.get("window", 4))
    if len(h) < w + 1:
        return None
    last = h[-1]
    n = _num(last.get("n_steps"))
    clips = [_num(last.get("grad_clip_steps_main")), _num(last.get("grad_clip_steps_indicator"))]
    if not n or all(c is None for c in clips):
        return Skip("no clip counts or step count in the epoch logs")
    share = max(c for c in clips if c is not None) / n
    ls = [_num(r.get("loss")) for r in h[-(w + 1):]]
    if any(x is None for x in ls):
        return None
    d = np.diff(ls)
    zig = float(np.mean(d[1:] * d[:-1] < 0)) if len(d) > 1 else 0.0
    return share * zig, f"clipped share {share:.2f} x loss zigzag {zig:.2f} over the last {w + 1} epochs"


_CORE_WEIGHT = {"point": "lambda_point", "dir": "lambda_dir", "crps": "lambda_crps", "nll": "lambda_nll_outer"}


def _core_terms(row, p) -> List[str]:
    out = []
    for t in p.get("core_terms", list(_CORE_WEIGHT)):
        lam = _num(row.get(_CORE_WEIGHT.get(t, f"lambda_{t}")))
        if lam is not None and lam > 0:
            out.append(t)
    return out


def _grad_shares(row, p):
    g = str(p.get("group", "trunk"))
    return {k[len("probe_grad_share_"):-len(g) - 1]: _num(v) for k, v in row.items()
            if k.startswith("probe_grad_share_") and k.endswith("_" + g) and _num(v) is not None}


def _min_lr_sum(p) -> float:
    """The optional param ``min_lr_sum`` of ``grad_share_low`` and ``grad_share_high`` (NT-426): 0 when it is absent
    or null. Anything but a finite number of at least 0 (a bool too) raises ValueError: a thresholds file is frozen,
    so a malformed gate is a defect to show, not one to guess around."""
    v = p.get("min_lr_sum")
    if v is None:
        return 0.0
    try:
        g = float("nan") if isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        g = float("nan")
    if not math.isfinite(g) or g < 0:
        raise ValueError(f"min_lr_sum must be a finite number >= 0 (a summed learning rate), got {v!r}")
    return g


def _lr_clock(h):
    """The LR clock of the last epoch row of ``h`` (NT-426): c_e = the sum over the earlier rows ``h[:-1]`` of
    ``lr_used`` x ``n_steps``, the main optimizer's summed learning rate before epoch e starts (0 at the first epoch).

    ``lr_used`` is the rate the epoch trained with: ``trainer.LearningRateInEffect`` reads it when the epoch starts, and
    ReduceLROnPlateau changes the rate only at an epoch's end, so the rate holds for the whole epoch. ``n_steps`` is the
    epoch's optimizer steps. Under Adam a weight first moves by about the learning rate per step, so the clock, not the
    step count or the epoch index, says how far a zero-started kernel (``DIRECTION_DEEP_ZERO_INIT``) has grown, at any
    learning rate or ``PROBE_EVERY`` (NT-421). Summed left to right in float arithmetic, as
    ``runs/experiments/monitor_v6/nt356_shares.py`` does. A :class:`Skip` that names the param and the key when an
    earlier row has no finite value of either key."""
    c = 0.0
    for i, r in enumerate(h[:-1]):
        lr, n = _num(r.get("lr_used")), _num(r.get("n_steps"))
        if lr is None or n is None:
            keys = " and ".join(k for k, x in (("lr_used", lr), ("n_steps", n)) if x is None)
            return Skip(f"min_lr_sum needs the LR clock, the sum of lr_used x n_steps over the earlier epochs; epoch "
                        f"row {i} (0-based) has no finite {keys}")
        c += lr * n
    return c


def _lr_gate(h, p):
    """Whether the last epoch row of ``h`` may be judged under the param ``min_lr_sum`` (NT-426): True when the param is
    absent or 0 (today's behaviour) or the LR clock (:func:`_lr_clock`) is at least it; False when the clock is below it
    (the epoch is not evaluated); the clock's :class:`Skip` when it cannot be computed."""
    g = _min_lr_sum(p)
    if g <= 0:
        return True
    c = _lr_clock(h)
    return c if isinstance(c, Skip) else c >= g


def _grad_share_low(h, p, ctx):
    sh = _grad_shares(h[-1], p)
    if not sh:
        return Skip("no probe_grad_share_* in the logs (PROBE_GRADIENTS is off)")
    if sum(sh.values()) < 0.5:        # the shares of a group sum to 1: all zero = no probe step fell in this epoch
        return None
    gate = _lr_gate(h, p)             # NT-426: after the checks above, before the evaluation
    if gate is not True:
        return gate if isinstance(gate, Skip) else None
    core = [t for t in _core_terms(h[-1], p) if t in sh]
    if not core:
        return None
    t = min(core, key=lambda x: sh[x])
    return sh[t], f"gradient share of '{t}' in the {p.get('group', 'trunk')} group"


def _grad_share_high(h, p, ctx):
    sh = _grad_shares(h[-1], p)
    if not sh:
        return Skip("no probe_grad_share_* in the logs (PROBE_GRADIENTS is off)")
    if sum(sh.values()) < 0.5:
        return None
    gate = _lr_gate(h, p)             # NT-426, as in _grad_share_low
    if gate is not True:
        return gate if isinstance(gate, Skip) else None
    t = max(sh, key=lambda x: sh[x])
    return sh[t], f"gradient share of '{t}' in the {p.get('group', 'trunk')} group"


def _contrib_shares(row):
    """{term: |contrib_term| / sum of |contrib_*|} of one epoch row; {} without contrib_* (or a zero sum); None when a
    contrib_* is not finite.

    NT-385: on an epoch with masked steps every contrib_* is finite. A term the objective's guard replaced on a step
    counts its fallback 0 there (``CustomTrainModel._as_entered_total``), so the shares are those of the loss the
    optimizer minimised, and a core term masked on most steps reads as a small share. A non-finite contrib_* (strict
    mode, which masks nothing, or a run logged before NT-385) leaves the epoch without shares: computing them over the
    finite terms alone inflated every other term's share."""
    vals = {k[len("contrib_"):]: _num(v) for k, v in row.items() if k.startswith("contrib_")}
    if any(v is None for v in vals.values()):
        return None
    c = {k: abs(v) for k, v in vals.items()}
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()} if tot > _EPS else {}


def _masked_note(row) -> str:
    """'' when no loss-term guard fired in the epoch, else the counts by term, most first (NT-385): a value share
    then includes the masked steps at 0 for the masked term."""
    fired = {}
    for k, v in row.items():
        n = _num(v) if k.startswith("masked_") else None
        if n is not None and n > 0:
            fired[k[len("masked_"):]] = n
    if not fired:
        return ""
    top = ", ".join(f"{t} {n:g}" for t, n in sorted(fired.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
    return f"; loss-term guards fired this epoch ({top}): a masked term counts 0 on those steps"


def _no_shares(h) -> Skip:
    """Why the last epoch row of ``h`` gives no value shares (:func:`_contrib_shares` returned {}): no ``contrib_*`` in
    the logs at all, or every one is 0 (NT-391). All zero means the weighted loss entered ``total`` as 0 on every step
    of the epoch: the loss guards masked every step (``CustomTrainModel._as_entered_total`` puts a masked step's addends
    at 0), which the ``masked_*`` counts then show, or every loss weight is 0."""
    row = h[-1]
    if not any(str(k).startswith("contrib_") for k in row):
        return Skip("no contrib_* in the logs")
    fired = {k[len("masked_"):]: _num(v) for k, v in row.items() if str(k).startswith("masked_")}
    fired = {t: n for t, n in fired.items() if n is not None and n > 0}
    n_steps = _num(row.get("n_steps"))
    steps = f" of its {n_steps:g} steps" if n_steps is not None else ""
    if fired:
        top = ", ".join(f"{t} {n:g}" for t, n in sorted(fired.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
        return Skip(f"every contrib_* is 0 in epoch {len(h)}, an all-masked epoch: the weighted loss entered as 0 on "
                    f"every step{steps} (loss-term guards fired: {top})")
    return Skip(f"every contrib_* is 0 in epoch {len(h)} and no loss-term guard counted a masked step: the weighted "
                f"loss was 0 on every step{steps} (are all the loss weights 0?)")


def _value_share_low(h, p, ctx):
    sh = _contrib_shares(h[-1])
    if sh is None:
        return None                       # a non-finite contrib_* this epoch: no shares (NT-385)
    if not sh:
        return _no_shares(h)              # NT-391: no contrib_* at all, or an all-masked epoch
    core = [t for t in _core_terms(h[-1], p) if t in sh]
    if not core:
        return None
    t = min(core, key=lambda x: sh[x])
    return sh[t], f"value share of '{t}' in the weighted loss{_masked_note(h[-1])}"


def _value_share_high(h, p, ctx):
    sh = _contrib_shares(h[-1])
    if sh is None:
        return None                       # a non-finite contrib_* this epoch: no shares (NT-385)
    if not sh:
        return _no_shares(h)              # NT-391, as in _value_share_low
    t = max(sh, key=lambda x: sh[x])
    return sh[t], f"value share of '{t}' in the weighted loss{_masked_note(h[-1])}"


def _p_up_collapsed(h, p, ctx):
    if len(h) < int(p.get("min_epoch", 2)):
        return None
    hs = _horizons(h[-1], r"val_pred_up_rate_h(\d+)")
    if not hs:
        return Skip("no val_pred_up_rate_h* in the logs")
    vals = {i: _num(h[-1].get(f"val_pred_up_rate_h{i}")) for i in hs}
    vals = {i: v for i, v in vals.items() if v is not None}
    if not vals:
        return None
    i = min(vals, key=lambda k: min(vals[k], 1 - vals[k]))
    return min(vals[i], 1 - vals[i]), f"validation share of the minority call at h{i} (pred_up_rate {vals[i]:.3f})"


def _probe_min(h, p, key):
    v = {k: _num(x) for k, x in h[-1].items() if re.fullmatch(key, str(k)) and _num(x) is not None}
    return v


def _p_up_constant(h, p, ctx):
    v = _probe_min(h, p, r"probe/p_up_std_h\d+")
    if not v:
        return Skip("no output probe (no validation batch or the model has no direction heads)")
    k = min(v, key=lambda x: v[x])
    return v[k], f"std of P(up) over the probe batch, {k.split('/')[-1]}"


def _sigma_collapse(h, p, ctx):
    v = _probe_min(h, p, r"probe/sigma_ratio_h\d+")
    if not v:
        return Skip("no output probe")
    k = min(v, key=lambda x: v[x])
    return v[k], f"median sigma over the target's spread, {k.split('/')[-1]}"


def _sigma_explode(h, p, ctx):
    v = _probe_min(h, p, r"probe/sigma_ratio_h\d+")
    if not v:
        return Skip("no output probe")
    k = max(v, key=lambda x: v[x])
    return v[k], f"median sigma over the target's spread, {k.split('/')[-1]}"


def _gru_saturation(h, p, ctx):
    v = _num(h[-1].get("probe/gru_saturation"))
    if v is None:
        return Skip("no Bi-GRU output probe (the model has no Bidirectional layer or no probe batch)")
    return v, f"fraction of Bi-GRU outputs with |h| > {p.get('bound', 0.99)}"


def _periods_at_bounds(h, p, ctx):
    lo, hi = _num(ctx.get("period_lo")), _num(ctx.get("period_hi"))
    per = {k: _num(v) for k, v in h[-1].items() if str(k).startswith("period/") and _num(v) is not None}
    if lo is None or hi is None or not per:
        return Skip("no learned periods or no period bounds")
    tol = float(p.get("rel_tol", 0.01))
    at = [k for k, v in per.items() if abs(v - lo) <= tol * max(lo, 1.0) or abs(v - hi) <= tol * max(hi, 1.0)]
    return len(at) / len(per), f"{len(at)} of {len(per)} learned periods within {tol:.0%} of [{lo:g}, {hi:g}]"


def _lambda_at_clamp(h, p, ctx):
    lo, hi = _num(ctx.get("lam_lo")), _num(ctx.get("lam_hi"))
    names = list(p.get("terms", ["lambda_point", "lambda_dir", "lambda_crps", "lambda_var"]))
    vals = {k: _num(h[-1].get(k)) for k in names}
    vals = {k: v for k, v in vals.items() if v is not None}
    if lo is None or hi is None or not vals:
        return Skip("no loss weights or no calibration clamp")
    at = [k for k, v in vals.items() if abs(v - lo) <= 1e-3 * lo or abs(v - hi) <= 1e-3 * hi]
    return len(at) / len(vals), f"{', '.join(at) or 'none'} at the calibration clamp [{lo:g}, {hi:g}]"


def _gap_growth_at(h, p, ctx):
    """``gap_growth``'s statistic at the last epoch row of ``h`` (every epoch it is evaluated on, up to v6)."""
    k = int(p.get("epochs", 3))
    if len(h) < k + 1:
        return None
    gaps = []
    for r in h[-(k + 1):]:
        tr, va = _num(r.get("loss")), _num(r.get("val_loss"))
        if tr is None or va is None:
            return None
        gaps.append((va - tr) / max(abs(tr), _EPS))
    if any(b <= a for a, b in zip(gaps, gaps[1:])):       # must grow every epoch
        return 0.0, "gap not growing every epoch"
    return gaps[-1] - gaps[0], f"relative gap (val - train)/train {gaps[0]:.3f} -> {gaps[-1]:.3f} over {k} epochs"


def _val_far_at(h, p, ctx):
    """``val_far_below_baseline``'s statistic at the last epoch row of ``h`` (every epoch it is evaluated on, up to
    v6)."""
    if len(h) < int(p.get("min_epoch", 2)):
        return None
    hs = _horizons(h[-1], r"val_dir_loss_h(\d+)")
    diffs = []
    for i in hs:
        loss, rate = _num(h[-1].get(f"val_dir_loss_h{i}")), _num(h[-1].get(f"val_true_up_rate_h{i}"))
        if loss is not None and rate is not None:
            diffs.append(loss - _entropy(rate))
    if not diffs:
        return Skip("no baseline: no val_dir_loss_h* with val_true_up_rate_h* in the logs")
    return float(np.mean(diffs)), "mean over horizons of validation direction BCE minus the base-rate BCE"


# --------------------------------------------------------------------------- the served epoch (NT-382)
#: The trainer's rule for the epoch whose weights a run serves (D-011): the epoch-row key its restoring early stopper
#: watches, and whether the lowest ("min") or the highest ("max") value is the best.
DEFAULT_SERVED: Tuple[str, str] = ("val_loss", "min")
#: :class:`TrainingMonitor`'s default ``served``: read the rule from the model's Config when training begins
_SERVED_FROM_MODEL: Any = object()


def served_epoch_rule(config=None) -> Optional[Tuple[str, str]]:
    """How a run picks the epoch whose weights it serves (D-011), for the detectors' ``grace_epochs`` (NT-382).

    ``(key, mode)`` when the run has the restoring early stopper (``"early_stopping"`` in ``CALLBACKS``: EarlyStopping
    on ``val_loss`` with ``restore_best_weights``): ``trainer._serve_best_weights`` then serves the stopper's best epoch,
    the first epoch whose ``val_loss`` is strictly below every earlier finite one (Keras's ``_is_improvement``, min_delta
    0). None when it has none: the last epoch is served. ``config``: a Config, a mapping (a stored config.yaml read as a
    dict; a mapping without ``CALLBACKS`` has the defaults') or None (the trainer's default, :data:`DEFAULT_SERVED`).

    This is the one place the rule lives: the trainer's monitor (:func:`build_monitor` reads it from the run's Config
    before ``fit``; a :class:`TrainingMonitor` built otherwise reads the model's Config when training begins) and the
    replay of a stored run (``scripts/calibrate_monitor.run_context``) all put its value into the detectors' context as
    ``served``.

    NT-103 (``EPOCH_SELECT_METRIC``) builds the restoring stopper on the run's selection key, minimised, and serves the
    last epoch without one, so only the key changes: at its merge the last line here becomes ``return
    (epoch_select_key(config), "min")``, with ``epoch_select_key`` imported from ``neural_trade.core.config`` (it takes a
    Config, a stored config dict or None, and gives ``val_loss`` for a run before NT-103)."""
    if config is None:
        return DEFAULT_SERVED
    names = config.get("CALLBACKS") if isinstance(config, Mapping) else getattr(config, "CALLBACKS", None)
    if names is not None and "early_stopping" not in [str(n) for n in names]:
        return None
    return DEFAULT_SERVED                  # NT-103's merge: return (epoch_select_key(config), "min")


def _grace_epochs(p) -> Optional[int]:
    """The optional param ``grace_epochs`` of ``gap_growth`` and ``val_far_below_baseline`` (NT-382): None when it is
    absent or null (every epoch judged, as up to v6); else a whole number of epochs >= 0. Anything else (a bool, a
    fraction, a negative or non-finite number, text) raises ValueError: a thresholds file is frozen, so a malformed
    param is a defect to show."""
    v = p.get("grace_epochs")
    if v is None:
        return None
    ok = (not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating))
          and math.isfinite(float(v)) and float(v) >= 0 and float(v) == int(v))
    if not ok:
        raise ValueError(f"grace_epochs must be a whole number of epochs >= 0, got {v!r}")
    return int(v)


def _best_by_epoch(h, key: str, mode: str) -> List[Optional[int]]:
    """For each row of ``h``, the 1-based epoch of the best ``key`` up to it: the first strict optimum among the finite
    values (a tie or a non-finite value is never a new best, as Keras's EarlyStopping keeps its ``best_epoch``); None
    while no row so far has a finite value."""
    out: List[Optional[int]] = []
    best, at = None, None
    for i, r in enumerate(h):
        v = _num(r.get(key))
        if v is not None and (best is None or (v < best if mode == "min" else v > best)):
            best, at = v, i + 1
        out.append(at)
    return out


def judged_epochs(h, grace: int, served: Optional[Tuple[str, str]]) -> Set[int]:
    """The 1-based epochs of ``h`` that a detector with ``grace_epochs`` = ``grace`` (NT-382) has judged once it has
    seen ``h``: every epoch up to the best one so far by ``served`` = (key, mode) (the epoch the run would serve if it
    ended now, :func:`served_epoch_rule`), and every epoch that came more than ``grace`` epochs after the best one at
    its own time. So over a whole run: every epoch up to the served one, none of the next ``grace`` (the patience
    epochs, whose weights are never served and never shape the served ones), and every later epoch (they exist only
    when early stopping waits longer than ``grace``, as in NT-357's overfit). ``served`` None (the run serves its last
    epoch): every epoch."""
    n = len(h)
    if served is None:
        return set(range(1, n + 1))
    best = _best_by_epoch(h, served[0], served[1])
    out = set(range(1, (best[-1] or 0) + 1)) if n else set()
    out.update(j for j in range(1, n + 1) if best[j - 1] is not None and j - best[j - 1] > grace)
    return out


def _judged(fn: Evaluator, h, p, ctx, op: str = "gt"):
    """``fn`` (a detector's statistic at the last row of a history) under the param ``grace_epochs`` (NT-382).

    Absent or null: ``fn(h, p, ctx)``, exactly as up to v6. Else the epochs :func:`judged_epochs` adds at this epoch are
    judged (the last one, when it is the best so far or more than ``grace_epochs`` after it; earlier ones, when this
    epoch becomes the best and so shows they came before the served one), and the result is the most extreme of their
    values (``op``), with a detail that names the epoch; None when no epoch is added or none evaluates. ``fn``'s
    :class:`Skip` on the last row (the run lacks the keys) is returned as it is. A Skip also when no epoch row has the
    served key at all (it names the key), since then no epoch can be placed against the served one."""
    grace = _grace_epochs(p)
    res = fn(h, p, ctx)
    if grace is None or isinstance(res, Skip):
        return res
    served = ctx.get("served", DEFAULT_SERVED)
    if served is not None and not any(served[0] in r for r in h):
        return Skip(f"grace_epochs needs the served epoch's metric '{served[0]}' (the epoch the run serves is the best "
                    f"by it, D-011); no epoch row has it")
    n = len(h)
    new = sorted(judged_epochs(h, grace, served) - judged_epochs(h[:-1], grace, served))
    best = _best_by_epoch(h, served[0], served[1]) if served is not None else None
    worst = None
    for j in new:
        r = res if j == n else fn(h[:j], p, ctx)
        if r is None or isinstance(r, Skip):
            continue
        value, detail = r
        if value is None or not math.isfinite(value):
            continue
        if worst is None or (value > worst[0] if op == "gt" else value < worst[0]):
            worst = (value, detail, j)
    if worst is None:
        return None
    value, detail, j = worst
    if served is None:
        why = "the run serves its last epoch (no restoring early stopper), so every epoch is judged"
    elif j <= (best[-1] or 0):
        why = (f"epoch {j} is the best {served[0]} epoch so far" if j == best[-1] else
               f"epoch {j} comes before epoch {best[-1]}, the best {served[0]} epoch so far")
    else:
        why = (f"epoch {j} is {j - best[j - 1]} epochs after epoch {best[j - 1]}, the best {served[0]} epoch at the "
               f"time (beyond grace_epochs {grace})")
    return value, f"{detail} [judged: {why}]"


def _gap_growth(h, p, ctx):
    return _judged(_gap_growth_at, h, p, ctx, "gt")


def _val_far_below_baseline(h, p, ctx):
    return _judged(_val_far_at, h, p, ctx, "gt")


@dataclass(frozen=True)
class DetectorInfo:
    fn: Optional[Evaluator]
    op: str
    cause: str
    check: str


#: epoch detectors: evaluator, default operator, likely cause, what to check. Step detectors are in MonitorCore.
EPOCH_DETECTORS: Dict[str, DetectorInfo] = {
    "loss_flat": DetectorInfo(
        _loss_flat, "lt", "the learning rate is too low, or a path that carries the loss is dead",
        "lr_used and lr_indicator_used in metrics.jsonl; the per-term shares; the gradient census"),
    "loss_growth": DetectorInfo(
        _loss_growth, "gt", "the training loss rose against its best epoch: an LR too high or a drifting term",
        "the loss per term across epochs; grad_norm_max_*; the learning rates"),
    "oscillation_clipped": DetectorInfo(
        _oscillation, "gt", "the learning rate is too high: the loss zigzags while many steps are clipped",
        "grad_clip_steps_* / n_steps; lr_used; GRAD_CLIP_NORM"),
    "grad_share_low": DetectorInfo(
        _grad_share_low, "lt", "a loss term carries almost none of the gradient: a dead path or a tiny weight",
        "probe_grad_share_* per group; the term's weight; whether its output is constant"),
    "grad_share_high": DetectorInfo(
        _grad_share_high, "gt", "one loss term dominates the gradient",
        "probe_grad_share_* per group; the loss weights against the calibration reference"),
    "value_share_low": DetectorInfo(
        _value_share_low, "lt", "a core loss term contributes almost nothing to the weighted loss",
        "contrib_* in metrics.jsonl; the term's weight; its raw value"),
    "value_share_high": DetectorInfo(
        _value_share_high, "gt", "one loss term dominates the weighted loss",
        "contrib_* in metrics.jsonl; the loss weights"),
    "p_up_collapsed": DetectorInfo(
        _p_up_collapsed, "lt", "P(up) collapsed to one side: the direction head predicts a constant class",
        "val_pred_up_rate_h*, val_mean_dir_prob_h*; the direction head and its skip; the temperature fit"),
    "p_up_constant": DetectorInfo(
        _p_up_constant, "lt", "P(up) has no spread across inputs: the direction output ignores its input",
        "the direction head's inputs and bias; dead units before it; the skip's standardisation"),
    "sigma_collapse": DetectorInfo(
        _sigma_collapse, "lt", "sigma collapsed far below the target's spread (the variance head sits at its floor)",
        "var_at_floor_h*; VAR_FLOOR; the NLL and CRPS weights; the variance head's bias"),
    "sigma_explode": DetectorInfo(
        _sigma_explode, "gt", "sigma exploded far above the target's spread",
        "the variance head's pre-activation; VAR_CAP; the NLL weight and the learning rate"),
    "gru_saturation": DetectorInfo(
        _gru_saturation, "gt", "the Bi-GRU output is saturated at +-1: gates stuck, the trunk input too large",
        "the trunk input scale (TRUNK_INPUT_NORM); the indicator scale; the learning rate"),
    "periods_at_bounds": DetectorInfo(
        _periods_at_bounds, "gt", "learned indicator periods are stuck at their bounds",
        "period/* in metrics.jsonl against MOMENTUM_CLIP_MIN/MAX; the indicator learning rate"),
    "lambda_at_clamp": DetectorInfo(
        _lambda_at_clamp, "gt", "loss weights sit at the calibration clamp: the calibration could not balance the terms",
        "lambda_* against CALIB_LAMBDA_MIN/MAX; the calibration pass report"),
    "gap_growth": DetectorInfo(
        _gap_growth, "gt", "the train-validation gap grows every epoch: overfitting",
        "loss against val_loss per epoch; the epoch chosen by early stopping; the capacity"),
    "val_far_below_baseline": DetectorInfo(
        # an alarm's text adds the healthy levels of the file in use: detector_cause
        _val_far_below_baseline, "gt", "the validation direction loss is FAR worse than the base-rate predictor after "
        "epoch 1", "val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit"),
}
STEP_DETECTORS: Dict[str, DetectorInfo] = {
    "loss_spike": DetectorInfo(
        None, "gt", "a loss spike: a batch window's loss far above its recent median",
        "the batches around that step; grad_norm_max_*; the data around that time; the learning rate"),
    "divergence": DetectorInfo(
        None, "gt", "the loss diverged: non-finite, or far above its starting level for several observations",
        "the learning rate; grad_norm_max_*; the loss per term; the inputs' scale"),
}
ALL_DETECTORS: Dict[str, DetectorInfo] = {**STEP_DETECTORS, **EPOCH_DETECTORS}


def detector_cause(name: str, thresholds: Optional[Thresholds] = None, *, layout: Optional[str] = None) -> str:
    """The likely cause an alarm of ``name`` records under ``thresholds``: the detector's text, and for
    ``val_far_below_baseline`` also the healthy levels of the file in use (:data:`VAL_BASELINE_HEALTHY`), named by that
    file, since a typical healthy epoch sits well below a run's worst epoch and both differ per calibration. A file with
    layouts (NT-357) quotes the levels of the run's ``layout`` (:data:`VAL_BASELINE_HEALTHY_BY_LAYOUT`) and names it."""
    info = ALL_DETECTORS[name]
    if name != "val_far_below_baseline":
        return info.cause
    file = (thresholds.file if thresholds is not None else None) or "this thresholds set"
    if thresholds is not None and thresholds.layouts:
        where = f"{file} on layout '{layout}'" if layout is not None else f"{file} on a run of no listed layout"
        levels = VAL_BASELINE_HEALTHY_BY_LAYOUT.get((thresholds.version or "", layout or ""))
    else:
        where = file
        levels = VAL_BASELINE_HEALTHY.get(thresholds.version or "") if thresholds is not None else None
    if levels is None:
        return f"{info.cause} (no healthy levels are recorded for {where})"
    typical, worst = levels
    return (f"{info.cause} (on the healthy calibration runs of {where} a typical epoch sits {typical:+.2f} nats above "
            f"it, and the median run's worst epoch {worst:+.2f})")


def _fires(value: float, op: str, thr: float) -> bool:
    return value > thr if op == "gt" else value < thr


class MonitorCore:
    """The detectors and their state; no TensorFlow, no files. ``context`` carries the run's bounds:
    ``period_lo``, ``period_hi``, ``lam_lo``, ``lam_hi``; ``layout``: the thresholds file's layout the run is on
    (:func:`match_layout`; NT-357), whose thresholds the detectors that have one then use; and ``served``: the rule of
    the epoch the run serves (:func:`served_epoch_rule`; NT-382), read only by a detector with ``grace_epochs`` (absent:
    :data:`DEFAULT_SERVED`)."""

    def __init__(self, thresholds: Thresholds, context: Optional[Mapping[str, Any]] = None, *, log: Optional[AlarmLog] = None,
                 mode: str = DEFAULT_MONITOR_MODE):
        if mode not in ("on", "soft"):
            raise ValueError(f"MonitorCore mode must be 'on' or 'soft' ('off' builds no monitor), got {mode!r}")
        self.mode = mode
        self.th = thresholds
        self.ctx = dict(context or {})
        layout = self.ctx.get("layout")
        self.layout: Optional[str] = None if layout is None else str(layout)
        self.causes: Dict[str, str] = {n: detector_cause(n, thresholds, layout=self.layout) for n in ALL_DETECTORS}
        self.log = log if log is not None else AlarmLog(None)
        self.history: List[Dict[str, Any]] = []
        self.step = 0
        self.epoch = 0
        self._windows: deque = deque(maxlen=512)
        self._start: List[float] = []                # the first `warmup_windows` window losses: the starting level
        self._div_run = 0
        self._counts: Dict[str, int] = {}
        self._skipped: set = set()
        self.fired: Dict[str, str] = {}              # detector -> worst severity that fired
        self.values: Dict[str, List[float]] = {}     # detector -> its value at each epoch it was evaluated
        self.step_values: Dict[str, List[float]] = {"loss_spike": [], "divergence": []}   # per observation

    def _spec(self, name: str):
        s = self.th.spec(name, layout=self.layout)
        info = ALL_DETECTORS[name]
        if not s or s.get("threshold") is None or s.get("enabled") is False:
            return None
        return s, info

    def _raise(self, name, severity, value, thr, info, detail, op) -> Alarm:
        if self.th.has_layout_threshold(name, self.layout):     # NT-357: say whose threshold it is
            detail = f"{detail} [the threshold of layout '{self.layout}']"
        if severity == HARD and self.mode == "soft":      # NT-334: recorded, never stops the run
            severity = SOFT
            detail = f"{detail} [hard in the thresholds file; recorded as soft under MONITOR_MODE 'soft']"
        a = Alarm(detector=name, severity=severity, step=self.step, epoch=self.epoch, value=value, threshold=thr,
                  op=op, cause=self.causes.get(name, info.cause), check=info.check, detail=detail)
        prev = self.fired.get(name)
        if prev != HARD:
            self.fired[name] = severity
        if self._counts.get(name, 0) < self.th.max_alarms_per_detector:
            self._counts[name] = self._counts.get(name, 0) + 1
            self.log.write(a)
        else:
            self.log.alarms.append(a)                # in memory for the summary; not written again
        return a

    def _finish(self, alarms: List[Alarm]) -> List[Alarm]:
        hard = next((a for a in alarms if a.severity == HARD), None)
        if hard is not None:
            raise HardAlarmError(
                f"hard alarm '{hard.detector}' at step {hard.step} (epoch {hard.epoch}): value {hard.value:.6g} "
                f"{'above' if hard.op == 'gt' else 'below'} the threshold {hard.threshold:.6g}; {hard.detail}. "
                f"Likely cause: {hard.cause}. Check: {hard.check}.", hard.detector, hard)
        return alarms

    # -- steps
    def observe_window_loss(self, step: int, loss: float) -> List[Alarm]:
        """``loss``: the mean loss of the last ``every_steps`` batches."""
        self.step = int(step)
        out: List[Alarm] = []
        spec = self._spec("divergence")
        if spec is not None:
            s, info = spec
            p = s.get("params") or {}
            if not math.isfinite(loss):
                out.append(self._raise("divergence", s.get("severity", HARD), float("inf"), float(s["threshold"]),
                                       info, "the loss is not finite", "gt"))
            else:
                warm = int(p.get("warmup_windows", 5))
                if len(self._start) >= warm:
                    ref = float(np.median(self._start))
                    ratio = loss / ref if ref > _EPS else 0.0
                    self.step_values["divergence"].append(ratio)
                    self._div_run = self._div_run + 1 if ratio > float(s["threshold"]) else 0
                    if self._div_run >= int(p.get("consecutive", 3)):
                        out.append(self._raise("divergence", s.get("severity", HARD), ratio, float(s["threshold"]), info,
                                               f"window loss {loss:.4g} against its starting level {ref:.4g}, "
                                               f"{self._div_run} observations in a row", "gt"))
        spec = self._spec("loss_spike")
        if spec is not None and math.isfinite(loss):
            s, info = spec
            p = s.get("params") or {}
            n = int(p.get("window", 20))
            recent = list(self._windows)[-n:]
            if len(recent) >= int(p.get("min_points", 8)):
                ref = float(np.median(recent))
                ratio = loss / ref if ref > _EPS else 0.0
                self.step_values["loss_spike"].append(ratio)
                if ratio > float(s["threshold"]):
                    out.append(self._raise("loss_spike", s.get("severity", SOFT), ratio, float(s["threshold"]), info,
                                           f"window loss {loss:.4g} against the median {ref:.4g} of the last "
                                           f"{len(recent)} windows", "gt"))
        if math.isfinite(loss):
            self._windows.append(loss)
            if len(self._start) < int(((self.th.spec("divergence").get("params")) or {}).get("warmup_windows", 5)):
                self._start.append(loss)
        return self._finish(out)

    # -- epochs
    def observe_epoch(self, row: Mapping[str, Any]) -> List[Alarm]:
        self.history.append(dict(row))
        self.epoch = len(self.history)
        out: List[Alarm] = []
        for name, info in EPOCH_DETECTORS.items():
            spec = self._spec(name)
            if spec is None:
                continue
            s, _ = spec
            res = info.fn(self.history, s.get("params") or {}, self.ctx)
            if res is None:
                continue
            if isinstance(res, Skip):
                if name not in self._skipped:
                    self._skipped.add(name)
                    self.log.write(Alarm(detector=name, severity=SKIPPED, step=self.step, epoch=self.epoch,
                                         value=None, threshold=float(s["threshold"]), op=s.get("op", info.op),
                                         cause="not evaluated on this run", check="", detail=str(res)))
                continue
            value, detail = res
            if value is not None and math.isfinite(value):
                self.values.setdefault(name, []).append(float(value))
            op = s.get("op", info.op)
            if value is not None and math.isfinite(value) and _fires(value, op, float(s["threshold"])):
                out.append(self._raise(name, s.get("severity", SOFT), float(value), float(s["threshold"]), info, detail, op))
        return self._finish(out)


# --------------------------------------------------------------------------- the callback
def _finite(obj, path: str, bad: List[str]):
    """``obj`` with every non-finite float replaced by None; the paths of the replaced values go to ``bad``."""
    if isinstance(obj, float) or isinstance(obj, np.floating):
        if math.isfinite(float(obj)):
            return float(obj)
        bad.append(path)
        return None
    if isinstance(obj, Mapping):
        return {k: _finite(v, f"{path}/{k}" if path else str(k), bad) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v, f"{path}[{i}]", bad) for i, v in enumerate(obj)]
    return obj


def _bounds_of(model) -> Dict[str, float]:
    cfg = getattr(model, "config", None)
    out: Dict[str, float] = {}
    try:
        out["period_lo"] = float(cfg.MOMENTUM_CLIP_MIN)
        out["period_hi"] = float(cfg.momentum_clip_max)
        out["lam_lo"] = float(cfg.CALIB_LAMBDA_MIN)
        out["lam_hi"] = float(cfg.CALIB_LAMBDA_MAX)
    except (AttributeError, TypeError, ValueError):
        pass
    return out


def build_output_probe(model):
    """``(probe, gru_index)`` for the output statistics of ``model`` (a ``CustomTrainModel`` or a bare Keras model): a
    compiled function returning the base model's 3N + 1 predictive outputs (not the unsigned head's, NT-320), plus the
    Bi-GRU's output at index ``gru_index`` when the model has a ``Bidirectional`` layer (``gru_index`` None otherwise).
    The probe :class:`TrainingMonitor` runs once per epoch end; the screen (NT-358) runs the same probe once at a
    trial's end."""
    from neural_trade.training.unsigned import split_model_outputs
    base = getattr(model, "base_model", None) or model
    # a copy (the Bi-GRU's output is appended below); the unsigned head's logits (NT-320) found by name, left out
    outs = list(split_model_outputs(base, base.outputs)[0])
    gru = next((ly for ly in base.layers if isinstance(ly, tf.keras.layers.Bidirectional)), None)
    gru_index = None
    if gru is not None:
        gru_index = len(outs)
        outs.append(gru.output)
    probe_model = tf.keras.Model(base.inputs, outs)
    # compiled once (a fixed batch): eager dispatch of the recurrent trunk dominated the cost
    return tf.function(lambda x: probe_model(x, training=False)), gru_index


def output_probe_stats(res: Sequence[Any], gru_index: Optional[int], y, thresholds: Thresholds) -> Dict[str, float]:
    """The output detectors' statistics of one probe pass (``res``: the probe's outputs as numpy arrays, ``y``: the
    probe windows' scaled targets or None): ``probe/p_up_std_h<i>`` (the spread of P(up)), ``probe/sigma_ratio_h<i>``
    (the median sigma over the target's spread) and ``probe/gru_saturation`` (the fraction of Bi-GRU outputs with |h|
    above the ``gru_saturation`` detector's ``bound`` in ``thresholds``). Read by ``p_up_constant``,
    ``sigma_collapse``, ``sigma_explode`` and ``gru_saturation``."""
    out: Dict[str, float] = {}
    n_out = len(res) - (1 if gru_index is not None else 0)
    n_h = (n_out - 1) // 3
    for i in range(n_h):
        p_up = res[3 * i + 1].reshape(-1)
        var = np.maximum(res[3 * i + 2].reshape(-1), 0.0)
        out[f"probe/p_up_std_h{i}"] = float(np.std(p_up))
        spread = float(np.std(y[:, i])) if y is not None and y.ndim == 2 and y.shape[1] > i else 1.0
        out[f"probe/sigma_ratio_h{i}"] = float(np.median(np.sqrt(var)) / max(spread, _EPS))
    if gru_index is not None:
        bound = float((thresholds.spec("gru_saturation").get("params") or {}).get("bound", 0.99))
        out["probe/gru_saturation"] = float(np.mean(np.abs(res[gru_index]) > bound))
    return out


class TrainingMonitor(tf.keras.callbacks.Callback):
    """Evaluate the detectors during ``fit``; see the module docstring.

    ``probe_x`` / ``probe_y``: a fixed batch of validation windows (and its scaled targets) for the output
    statistics; ``None`` skips them (their detectors record "skipped").

    ``served`` (NT-382): the rule of the epoch the run serves, ``(epoch-row key, "min" or "max")`` or None when it serves
    its last epoch (:func:`served_epoch_rule`), read by a detector with ``grace_epochs``. Not given, it is read from the
    model's Config when training begins; :func:`build_monitor` passes the run Config's rule, read before ``fit``, so
    ``fit`` reads no Config field for it."""

    def __init__(self, run_dir=None, *, thresholds: Optional[Thresholds] = None, thresholds_path=None,
                 probe_x=None, probe_y=None, run_id: Optional[str] = None, mode: str = DEFAULT_MONITOR_MODE,
                 served: Any = _SERVED_FROM_MODEL):
        super().__init__()
        if mode not in ("on", "soft"):
            raise ValueError(f"TrainingMonitor mode must be 'on' or 'soft' ('off' builds no monitor), got {mode!r}")
        if served is not _SERVED_FROM_MODEL and served is not None:
            try:
                key, how = served
            except (TypeError, ValueError):
                key, how = None, None
            if not isinstance(key, str) or how not in ("min", "max"):
                raise ValueError(f"TrainingMonitor served must be None or (an epoch-row key, 'min' or 'max'), "
                                 f"got {served!r}")
            served = (key, how)
        self._served = served
        self.mode = mode
        self.thresholds = thresholds or load_thresholds(thresholds_path)
        self.log = AlarmLog(run_dir)
        self.run_id = run_id
        self.core: Optional[MonitorCore] = None
        self.probe_x, self.probe_y = probe_x, probe_y
        self._probe_model = None
        self._gru_index = None
        self._every = self.thresholds.every_steps
        self._batches = 0
        self._k0, self._m0 = 0, 0.0
        self._steps_in_epoch = 0
        self.seconds_batch = 0.0
        self.seconds_epoch = 0.0
        self.n_batch_calls = 0
        self.epoch_costs: List[Dict[str, float]] = []     # per epoch: wall seconds, steps, this callback's seconds
        self._t_epoch = 0.0
        self._sb0 = 0.0
        self._epoch_idx = 0
        self._probe_detail: Dict[str, Any] = {}
        # NT-429: the probe of the epoch in progress, read when its validation pass ends (on_test_end), before any
        # callback's on_epoch_end can restore other weights: (epoch, stats, histograms, seconds); None until then
        self._in_epoch = False
        self._epoch_probe: Optional[tuple] = None
        self.n_write_errors = 0
        self._errors_reported = 0
        # a device sync is forced only here, for the one scalar read every `every_steps` batches
        self._supports_tf_logs = True

    # -- setup
    def on_train_begin(self, logs=None):
        ctx = _bounds_of(self.model)
        # NT-357: the file's layout this run is on, from the model's Config (None without layouts or without a match;
        # telemetry: a failure to match only leaves the run on no layout, with v2's values in v3)
        try:
            ctx["layout"] = match_layout(self.thresholds.layouts, getattr(self.model, "config", None))
        except Exception:
            ctx["layout"] = None
            _log.warning("TrainingMonitor: the run's layout was not matched; the top-level thresholds apply",
                         exc_info=True)
        # NT-382: the rule of the epoch this run serves, for a detector with grace_epochs: as build_monitor read it from
        # the run's Config before fit (so fit reads no Config field for it), else from the model's Config (CALLBACKS)
        if self._served is not _SERVED_FROM_MODEL:
            ctx["served"] = self._served
        else:
            try:
                ctx["served"] = served_epoch_rule(getattr(self.model, "config", None))
            except Exception:
                ctx["served"] = DEFAULT_SERVED
                _log.warning("TrainingMonitor: the served epoch's rule was not read; the trainer's default applies",
                             exc_info=True)
        self.core = MonitorCore(self.thresholds, ctx, log=self.log, mode=self.mode)
        self._build_probe()
        self._batches = 0
        if self.log.path is not None:
            try:
                self.log.path.parent.mkdir(parents=True, exist_ok=True)
                # the thresholds in use (NT-333): the frozen version, the file (relative to the project root when it
                # is inside it, so the record reads the same on another machine), the full path and the sha256; the
                # layout (NT-357) and the thresholds it gives the detectors that have one
                layout = self.core.layout
                by_layout = {n: self.thresholds.spec(n, layout=layout)["threshold"] for n in ALL_DETECTORS
                             if self.thresholds.has_layout_threshold(n, layout)}
                (self.log.path.parent / "monitor.json").write_text(json.dumps(
                    {"run_id": self.run_id, "mode": self.mode, "thresholds": self.thresholds.version,
                     "thresholds_file": self.thresholds.file, "thresholds_path": self.thresholds.path,
                     "thresholds_sha256": self.thresholds.sha256, "every_steps": self._every,
                     "probe_samples": 0 if self.probe_x is None else int(len(self.probe_x)),
                     "layout": layout, "layout_thresholds": by_layout}, indent=2),
                    encoding="utf-8")
            except Exception:
                _log.warning("TrainingMonitor: monitor.json not written", exc_info=True)

    def _build_probe(self):
        self._probe_model = None
        if self.probe_x is None or self.thresholds.probe_samples <= 0:
            return
        try:
            self._probe_model, self._gru_index = build_output_probe(self.model)
            self.probe_x = tf.constant(np.asarray(self.probe_x, dtype=np.float32))
        except Exception:
            _log.warning("TrainingMonitor: the output probe could not be built", exc_info=True)

    # -- steps
    def _append(self, name: str, obj: Mapping[str, Any]) -> None:
        """One JSON line next to alarms.jsonl (telemetry: never raises). A non-finite number is written as null and its
        path listed under ``nonfinite``, so the line (and the panel's view of that epoch) is kept. The first failed write
        is logged with its traceback; later ones are only counted (``n_write_errors``, one summary line per epoch)."""
        if self.log.path is None:
            return
        try:
            bad: List[str] = []
            clean = _finite(obj, "", bad)
            if bad:
                clean = {**clean, "nonfinite": bad}
            with open(self.log.path.parent / name, "a", encoding="utf-8") as f:
                f.write(json.dumps(clean, allow_nan=False) + "\n")
        except Exception:
            self.n_write_errors += 1
            if self.n_write_errors == 1:
                _log.warning("TrainingMonitor: could not write %s (further failures are only counted)", name, exc_info=True)

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_idx = int(epoch)
        self._k0, self._m0, self._steps_in_epoch = 0, 0.0, 0
        self._t_epoch, self._sb0 = time.perf_counter(), self.seconds_batch
        self._in_epoch, self._epoch_probe = True, None

    def on_test_end(self, logs=None):
        """The output probe of the epoch in progress (NT-429). Inside ``fit`` the validation pass ends each epoch before
        any callback's ``on_epoch_end``, so the probe here reads the weights this epoch trained. At ``on_epoch_end`` it
        would read whatever an earlier callback left: at the epoch where EarlyStopping stops the run, the best epoch's
        weights, which it restores there (monitor_v5's cell ``cal_b`` B:-10 logged epoch 1's probe again under epoch 7).
        :meth:`on_epoch_end` uses these statistics; an epoch without a validation pass is probed there, as before. A
        validation pass outside an epoch (``evaluate`` after ``fit``) is not probed."""
        if self.core is None or not self._in_epoch or self._probe_model is None:
            return
        t0 = time.perf_counter()
        stats = self._probe_stats()
        self._epoch_probe = (self._epoch_idx, stats, self._probe_detail, time.perf_counter() - t0)

    def on_train_batch_end(self, batch, logs=None):
        self._steps_in_epoch += 1
        self._batches += 1
        k = self._steps_in_epoch
        if k % self._every:
            return
        t0 = time.perf_counter()
        try:
            m = float((logs or {}).get("loss"))
        except (TypeError, ValueError):
            return
        try:
            if math.isfinite(m):
                w = (k * m - self._k0 * self._m0) / (k - self._k0)
            else:
                w = float("nan")
            self._k0, self._m0 = k, m if math.isfinite(m) else self._m0
            self._append(STEPS_FILE, {"step": self._batches, "epoch": self._epoch_idx, "batch": k,
                                      "loss": float(w) if math.isfinite(w) else None})
            if self.core is not None:
                self.core.observe_window_loss(self._batches, w)
        finally:
            self.seconds_batch += time.perf_counter() - t0
            self.n_batch_calls += 1

    # -- epochs
    def _probe_stats(self) -> Dict[str, float]:
        """The detectors' probe statistics. This block is the one NT-327 shipped; the panel's histograms are computed
        in :meth:`_probe_hists`, behind their own guard, so a failure there never changes what the detectors read."""
        out: Dict[str, float] = {}
        self._probe_detail = {}
        if self._probe_model is None:
            return out
        res, n_h, y = None, 0, None
        try:
            x = self.probe_x
            res = self._probe_model(x)
            res = [np.asarray(r) for r in (res if isinstance(res, (list, tuple)) else [res])]
            n_out = len(res) - (1 if self._gru_index is not None else 0)
            n_h = (n_out - 1) // 3
            y = np.asarray(self.probe_y) if self.probe_y is not None else None
            out.update(output_probe_stats(res, self._gru_index, y, self.thresholds))
        except Exception:
            _log.warning("TrainingMonitor: the output probe failed", exc_info=True)
            return out
        self._probe_hists(res, n_h, y)
        return out

    def _probe_hists(self, res, n_h: int, y) -> None:
        """Histograms and quantiles of P(up) and sigma for ``probe.jsonl`` (NT-328). Own guard: nothing here may touch the
        detectors' inputs; an empty probe batch just leaves the panel's distributions without that epoch."""
        try:
            hist: Dict[str, Any] = {"p_up": {}, "log10_sigma_ratio": {}, "p_up_q": {}, "sigma_ratio_q": {}}
            for i in range(n_h):
                p_up = res[3 * i + 1].reshape(-1)
                var = np.maximum(res[3 * i + 2].reshape(-1), 0.0)
                spread = float(np.std(y[:, i])) if y is not None and y.ndim == 2 and y.shape[1] > i else 1.0
                ratio = np.sqrt(var) / max(spread, _EPS)
                lr = np.log10(np.maximum(ratio, 10.0 ** LOG10_SIGMA_EDGES[0]))
                hist["p_up"][f"h{i}"] = np.histogram(np.clip(p_up, 0.0, 1.0), bins=P_UP_EDGES)[0].astype(int).tolist()
                hist["log10_sigma_ratio"][f"h{i}"] = np.histogram(
                    np.clip(lr, LOG10_SIGMA_EDGES[0], LOG10_SIGMA_EDGES[-1]), bins=LOG10_SIGMA_EDGES)[0].astype(int).tolist()
                hist["p_up_q"][f"h{i}"] = [float(v) for v in np.quantile(p_up, [0.05, 0.5, 0.95])]
                hist["sigma_ratio_q"][f"h{i}"] = [float(v) for v in np.quantile(ratio, [0.05, 0.5, 0.95])]
            if self._gru_index is not None:
                hist["gru_abs_q"] = [float(v) for v in np.quantile(np.abs(res[self._gru_index]), [0.5, 0.9, 0.99])]
            self._probe_detail = hist
        except Exception:
            self._probe_detail = {}
            _log.debug("TrainingMonitor: the probe histograms were not computed", exc_info=True)

    def _row(self, epoch, logs) -> Dict[str, Any]:
        row: Dict[str, Any] = {"epoch": int(epoch), "n_steps": self._steps_in_epoch}
        row.update({k: v for k, v in (logs or {}).items()})
        model = self.model
        if hasattr(model, "get_lambda_values"):
            try:
                row.update(model.get_lambda_values())
            except Exception:
                _log.debug("loss weights not read", exc_info=True)
        layer = getattr(model, "_indicator_layer", None)
        if layer is not None and hasattr(layer, "get_learned_parameters"):
            try:
                row.update({f"period/{k}": v for k, v in layer.get_learned_parameters().items()})
            except Exception:
                _log.debug("learned periods not read", exc_info=True)
        if self._epoch_probe is not None and self._epoch_probe[0] == int(epoch):
            row.update(self._epoch_probe[1])        # read when this epoch's validation ended (NT-429)
            self._probe_detail = self._epoch_probe[2]
        else:
            row.update(self._probe_stats())
        return row

    def on_epoch_end(self, epoch, logs=None):
        if self.core is None:
            return
        t0 = time.perf_counter()
        try:
            clean = {}
            for k, v in (logs or {}).items():
                try:
                    clean[k] = float(v)
                except (TypeError, ValueError):
                    continue
            self.core.step = self._batches
            row = self._row(epoch, clean)
            if self._probe_detail:
                self._append(PROBE_FILE, {"epoch": int(epoch), "step": self._batches, "time": time.time(),
                                          "stats": {k: v for k, v in row.items() if k.startswith("probe/")},
                                          "p_up_edges": P_UP_EDGES, "log10_sigma_edges": LOG10_SIGMA_EDGES,
                                          **self._probe_detail})
            if self.n_write_errors > self._errors_reported:
                _log.warning("TrainingMonitor: %d telemetry write(s) failed in epoch %d (%d in all)",
                             self.n_write_errors - self._errors_reported, int(epoch) + 1, self.n_write_errors)
                self._errors_reported = self.n_write_errors
            self.core.observe_epoch(row)
        finally:
            now = time.perf_counter()
            # the probe read at on_test_end (NT-429) counts as this epoch-end work, as when it ran here
            probe_s = self._epoch_probe[3] if self._epoch_probe is not None else 0.0
            self.seconds_epoch += now - t0 + probe_s
            self.epoch_costs.append({"epoch_wall_s": now - self._t_epoch, "steps": self._steps_in_epoch,
                                     "monitor_batch_s": self.seconds_batch - self._sb0,
                                     "monitor_epoch_end_s": now - t0 + probe_s})
            self._in_epoch, self._epoch_probe = False, None

    def cost(self) -> Dict[str, float]:
        """Seconds this callback spent: per ``on_train_batch_end`` call that read the loss, and per epoch end."""
        return {"seconds_batch_total": self.seconds_batch, "batch_reads": self.n_batch_calls,
                "seconds_epoch_total": self.seconds_epoch}


def monitor_mode_of(config=None) -> str:
    """``config.MONITOR_MODE`` (NT-334); ``"on"`` for no config or a config object without the field."""
    mode = str(getattr(config, "MONITOR_MODE", DEFAULT_MONITOR_MODE) or DEFAULT_MONITOR_MODE)
    if mode not in MONITOR_MODES:
        raise ValueError(f"MONITOR_MODE={mode!r} is not one of {', '.join(MONITOR_MODES)}")
    return mode


def monitor_thresholds_of(config=None) -> str:
    """``config.MONITOR_THRESHOLDS`` (NT-333): a version (``"v1"``, ``"v2"``) or a file path; :data:`DEFAULT_THRESHOLDS`
    for no config or an object without the field. (A stored Config without the key already reads as ``"v1"``:
    ``Config.from_stored_dict``.)"""
    return str(getattr(config, "MONITOR_THRESHOLDS", None) or DEFAULT_THRESHOLDS)


def build_monitor(config=None, run_dir=None, *, val_x=None, val_y=None, run_id=None,
                  thresholds_path=None, thresholds: Optional[Thresholds] = None) -> Optional[TrainingMonitor]:
    """The trainer's constructor: ``None`` when ``config.MONITOR_MODE`` is ``off`` (NT-334; nothing is loaded or built)
    or the thresholds file says ``enabled: false``. ``val_x`` / ``val_y`` (the validation windows and their scaled
    targets) feed the output probe, cut to ``probe_samples``. The thresholds: ``thresholds`` (a loaded set), else
    ``thresholds_path`` (a version or a file), else ``config.MONITOR_THRESHOLDS`` (NT-333; the trainer passes it as
    ``thresholds_path``). The served epoch's rule (NT-382, :func:`served_epoch_rule`) is read from ``config`` here,
    before ``fit``; with no ``config`` the monitor reads the model's when training begins."""
    mode = monitor_mode_of(config)
    if mode == "off":
        return None
    th = thresholds if thresholds is not None else load_thresholds(
        thresholds_path if thresholds_path is not None else monitor_thresholds_of(config))
    if not th.enabled:
        return None
    n = th.probe_samples
    px = None if val_x is None or n <= 0 else np.asarray(val_x)[:n]
    py = None if val_y is None or n <= 0 else np.asarray(val_y)[:n]
    served: Any = _SERVED_FROM_MODEL
    if config is not None:
        try:
            served = served_epoch_rule(config)
        except Exception:
            served = DEFAULT_SERVED
            _log.warning("build_monitor: the served epoch's rule was not read; the trainer's default applies",
                         exc_info=True)
    return TrainingMonitor(run_dir, thresholds=th, probe_x=px, probe_y=py, run_id=run_id, mode=mode, served=served)


__all__ = ["DEFAULT_MONITOR_MODE", "MONITOR_MODES", "monitor_mode_of", "LOG10_SIGMA_EDGES", "PROBE_FILE", "P_UP_EDGES", "STEPS_FILE", "ALL_DETECTORS", "EPOCH_DETECTORS", "STEP_DETECTORS", "HardAlarmError", "MonitorCore", "Skip",
           "Thresholds", "TrainingMonitor", "build_monitor", "build_output_probe", "output_probe_stats", "load_thresholds", "match_layout",
           "check_params", "DEFAULT_SERVED", "served_epoch_rule", "judged_epochs",
           "DEFAULT_THRESHOLDS", "FROZEN_SHA256", "THRESHOLDS_FILE", "THRESHOLDS_FILES", "VAL_BASELINE_HEALTHY",
           "VAL_BASELINE_HEALTHY_BY_LAYOUT", "detector_cause", "monitor_thresholds_of"]
