"""NT-481 criterion 4: QA's mutants M5, M12 and M15 of NT-103 (D:/Разобрать/nt/nt_scratch_1223/qa103/make_mutants.py),
made on this branch's src. Each is one textual replacement that must match exactly once, written into a copy of src/
alone (as QA's harness did), so the tests run against it with ``-o pythonpath=<copy>/src``.

M5 is QA's "the recorded value is val_loss" at the call site, which NT-481 moved into ``_selected_value``; M5b is the
same mutation inside ``_selected_value``. BASE is the unmutated copy: every test must pass against it.

    python mutants.py <src> <out> [names...]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

TR = "neural_trade/training/trainer.py"
LR = "neural_trade/notebook/longrun.py"
TD = "neural_trade/visualization/training_dashboard.py"

M = {
    "BASE": None,
    "M5_recorded_value_is_val_loss": (
        TR, "        weights_select_value = _selected_value(select_key, history, weights_epoch, weights_val_loss)",
        "        weights_select_value = weights_val_loss"),
    "M5b_selected_value_is_val_loss": (
        TR, '    return val_loss if select_key == "val_loss" else _logged_at(history, select_key, epoch)',
        "    return val_loss"),
    "M12_longrun_val_loss": (
        LR, '    return EPOCH_SELECT_KEYS.get(name, "val_loss") if isinstance(name, str) else "val_loss"',
        '    return "val_loss"'),
    "M15_dashboard_val_loss": (
        TD, '    key = selection_key(df, config, meta=meta)\n    vals = _col(df, key)',
        '    key = "val_loss"\n    vals = _col(df, key)'),
}

src, out = Path(sys.argv[1]), Path(sys.argv[2])
for name in sys.argv[3:] or list(M):
    d = out / name / "src"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__"))
    if M[name] is not None:
        rel, old, new = M[name]
        p = d / rel
        text = p.read_text(encoding="utf-8")
        assert text.count(old) == 1, (name, text.count(old))
        p.write_text(text.replace(old, new), encoding="utf-8")
    print("made", name, "->", d)
