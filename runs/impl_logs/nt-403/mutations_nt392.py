"""NT-403 after NT-392/394/136: mutations that drop one of the three switches from the view or its maths copies.

Each mutation replaces one exact text (it must occur once) in a source file of the view, runs the tests that should
catch it (one pytest process, -n 0), and restores the file byte for byte (checked by sha256), also on an error.
A mutation is caught when the selected tests fail. Run from the worktree root with PYTHONPATH=<worktree>/src:

    python runs/impl_logs/nt-403/mutations_nt392.py runs/impl_logs/nt-403/mutations_nt392.txt
"""
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHANNELS = ROOT / "src/neural_trade/visualization/indicator_channels.py"
TWINS = ROOT / "src/neural_trade/visualization/discovered_indicators.py"
T = "tests/test_viz_indicators.py::"
NT392 = T + "test_the_view_and_its_twins_draw_the_layers_warm_up_fill_nt392"
NT394 = T + "test_the_view_and_family_lines_draw_the_layers_volume_floor_nt394"
NT136 = T + "test_the_view_draws_each_channel_in_its_own_unit_under_the_layers_normalisation_nt136"
LISTED = T + "test_every_registered_channel_has_a_unit_and_every_layer_setting_is_listed_nt403"

MUTATIONS = [
    ("M1 lines() keeps the layer's normalised channel (the inverse of channel_affine dropped)", CHANNELS,
     "                if self._affines is not None:            # NT-136: the channel in its own unit again\n"
     "                    center, scale = self._affines[j][m]\n"
     "                    c = c * scale + center\n",
     "", [NT136]),
    ("M2 family_lines ignores INDICATOR_WARMUP", TWINS,
     'warmup=str(getattr(config, "INDICATOR_WARMUP", "off") or "off"),',
     'warmup="off",', [NT392]),
    ("M3 indicator_lines (the numpy twin) ignores warmup", TWINS,
     "    fill = _warmup_fill(warmup)\n",
     "    fill = _warmup_fill(warmup) and False\n", [NT392]),
    ("M4 family_lines ignores INDICATOR_VOLUME_FLOOR", TWINS,
     "volume_floor=vfloor * float(volume_unit) if (vfloor > 0.0 and volume_unit) else None)",
     "volume_floor=None)", [NT394]),
    ("M5 the view's layer is built without the run's three switches", CHANNELS,
     'self.layer = Layers.for_role(config, "indicators", config)',
     'self.layer = Layers.for_role(config, "indicators", config.copy(INDICATOR_WARMUP="off", '
     'INDICATOR_VOLUME_FLOOR=0.0, INDICATOR_NORMALIZE=False))', [NT392, NT394, NT136]),
    ("M6 LAYER_SETTINGS does not list the three switches", CHANNELS,
     '    "INDICATOR_WARMUP": "read by the layer: the warm-up fill of its zero-started states (NT-392), drawn as '
     'computed",\n'
     '    "INDICATOR_VOLUME_FLOOR": "read by the layer, in its input\'s volume units (NT-394)",\n'
     '    "INDICATOR_NORMALIZE": "read by the layer, (x - center) / scale per channel (NT-136): lines() maps each '
     'channel "\n'
     '                           "back to its own unit by indicators.channel_affine",\n',
     "", [LISTED]),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out_path: str) -> int:
    originals = {p: p.read_bytes() for p in (CHANNELS, TWINS)}
    hashes = {p: sha(p) for p in originals}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "tests"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    lines = [f"git HEAD: {head} ({'with uncommitted edits in src/tests' if dirty else 'src and tests committed'})",
             "sources before: " + ", ".join(f"{p.name} {h[:12]}" for p, h in hashes.items()), ""]
    caught_all = True
    for name, path, old, new, tests in MUTATIONS:
        text = originals[path].decode("utf-8")
        count = text.count(old)
        if count != 1:
            lines.append(f"{name}: the text to replace occurs {count} times; not run")
            caught_all = False
            continue
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            t0 = time.time()
            res = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-n", "0", "-q",
                                  "--tb=short", "-rf", *tests], cwd=ROOT, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", env={**os.environ, "COLUMNS": "400"})
            took = time.time() - t0
        finally:
            path.write_bytes(originals[path])
        assert sha(path) == hashes[path], f"{path} not restored"
        errors = [ln for ln in res.stdout.splitlines() if ln.startswith("E ")][:12]
        tail = errors + [ln for ln in res.stdout.splitlines() if ln.startswith(("FAILED", "ERROR")) or " passed" in ln
                         or " failed" in ln]
        caught = res.returncode == 1 and not any(" passed" in ln and "failed" not in ln for ln in tail[-1:])
        n_failed = sum(1 for ln in tail if ln.startswith("FAILED"))
        caught = caught and n_failed == len(tests)
        caught_all &= caught
        lines.append(f"{name}: {'CAUGHT' if caught else 'NOT CAUGHT'} ({n_failed} of {len(tests)} tests failed, "
                     f"pytest exit {res.returncode}, {took:.0f} s)")
        lines.extend("    " + ln[:400] for ln in tail)
        lines.append("")
    lines.append("sources after: " + ", ".join(f"{p.name} {sha(p)[:12]}" for p in originals) + " (restored)")
    lines.append(f"every mutation caught: {caught_all}")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if caught_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
