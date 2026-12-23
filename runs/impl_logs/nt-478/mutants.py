"""NT-478 (6): QA's 17 engine mutants of NT-315 (nt_scratch_1223/qa315/mutate.py), plus 6 of NT-478's new code, each
run on a scratch copy of the nt-478 worktree (src, tests, configs, pyproject.toml; the worktree is never touched)
against the tests named as its killers, one pytest process at a time (-n 0 -x). A survivor then runs the whole fast
part of its test file. QA's patterns are kept; ``latest_is_oldest`` is re-pointed at the repaired comparison
(NT-315's repair added the attempt number to it).

    python mutants.py [name ...]      (no names: baseline and all; "baseline" runs the unmutated copy)
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WT = Path("D:/Разобрать/nt/nt_478")
MUT = Path("D:/Разобрать/nt/nt_scratch_1223/nt478/mut")
SE = "src/neural_trade/serving/ensemble.py"
EE = "src/neural_trade/experiments/ensemble.py"
ST = "src/neural_trade/experiments/store.py"
SW = "src/neural_trade/experiments/sweep.py"
SC = "src/neural_trade/experiments/scenario.py"
CL = "src/neural_trade/cli.py"
CR = "scripts/check_run_evidence.py"
T = "tests/test_seed_ensemble.py::"
R = "tests/test_run_evidence.py::"

STORED = T + "test_the_stored_ensemble_is_the_logit_mean_the_raw_mean_and_the_mixture"
REFUSE = T + "test_members_of_another_fold_configuration_seed_or_dataset_are_refused_by_name"
SERVE = T + "test_the_serving_ensemble_combines_as_the_engine"
HASHES = [T + "test_every_shipped_scenario_keeps_its_hashes_with_the_option",
          T + "test_the_option_changes_no_hash_cell_or_run_id"]

MUTANTS = {
    # ---- QA's 17 (qa315/mutate.py), "expected" killers from QA_REPORT.md
    "members_calibrated_P": (EE, [('"direction_prob": dict(frame.direction_prob), "variance"',
                                   '"direction_prob": dict(frame.direction_prob_calibrated or frame.direction_prob), "variance"')],
                             [STORED]),
    "members_served_delta_as_raw": (EE, [('return {"delta_raw": dict(frame.meta["delta_raw"]), "delta": dict(frame.delta),',
                                          'return {"delta_raw": dict(frame.delta), "delta": dict(frame.delta),')],
                                    [STORED]),
    "reference_block_not_compared": (EE, [("            if m is not reference:\n                _check_same_block",
                                           "            if False:\n                _check_same_block")],
                                     [REFUSE, T + "test_a_member_that_cannot_join_is_refused_by_name",
                                      T + "test_a_non_finite_member_is_refused_by_name"],
                                     [T + "test_a_member_whose_stored_block_is_not_the_references_is_refused_by_name"]),
    "k_not_in_id": (EE, [('f"{ID_PREFIX}{configuration}__f{int(fold)}__k{len(ids)}-{members}-{scen}"',
                          'f"{ID_PREFIX}{configuration}__f{int(fold)}-{members}-{scen}"')],
                    [T + "test_an_ensemble_id_names_k_and_never_collides_with_a_run_id"]),
    "latest_is_oldest": (ST, [('len(r["run_dir"]), r["run_dir"]) > (', 'len(r["run_dir"]), r["run_dir"]) < (')],
                         [T + "test_the_newest_attempt_of_an_ensemble_is_ordered_by_its_number",
                          T + "test_the_scenario_path_records_a_refused_ensemble_and_lists_a_missing_member"]),
    "calibration_fit_on_oos": (EE, [("pipe.fit_from_arrays(predictions_dict=heads_cal, y_true_delta_raw=np.asarray(ref_cal.y, dtype=float),\n"
                                     "                             last_close=np.asarray(ref_cal.last_close, dtype=float),",
                                     "pipe.fit_from_arrays(predictions_dict=heads_oos, y_true_delta_raw=np.asarray(ref_oos.y, dtype=float),\n"
                                     "                             last_close=np.asarray(ref_oos.last_close, dtype=float),"),
                                    ('windows=arrays["cal"]["X"],\n                             pred_scale=pred_scale',
                                     'windows=arrays["test"]["X"],\n                             pred_scale=pred_scale')],
                               [STORED]),
    "no_dataset_check": (EE, [("        if fp != fp0:", "        if False:")], [REFUSE]),
    "no_config_check": (EE, [("        if diff:\n            shown", "        if False:\n            shown")], [REFUSE]),
    "no_fold_check": (EE, [("if (m.fold, m.fold_id) != (first.fold, first.fold_id):", "if False:")], [REFUSE]),
    "no_seed_check": (EE, [("        if m.seed in seeds:", "        if False:")], [REFUSE]),
    "no_status_check": (EE, [('        if status != "done":', "        if False:")],
                        [T + "test_a_member_that_cannot_join_is_refused_by_name"]),
    "no_nonfinite_check": (EE, [("bad = np.flatnonzero(~np.isfinite(v))", "bad = np.flatnonzero(np.zeros(v.shape, bool))")],
                           [T + "test_a_non_finite_member_is_refused_by_name"]),
    "serving_members_uncalibrated": (SE, [("batch_size=batch_size, calibrated=True)", "batch_size=batch_size, calibrated=False)")],
                                     [SERVE]),
    "serving_no_temperature": (SE, [('prob_cal, intervals = cal["direction_prob"], cal["intervals"]',
                                     'intervals = cal["intervals"]')], [SERVE]),
    "sweep_keeps_option": (SW, [(",\n                                   ensemble={})       # NT-315: a sweep ranks single-seed trials, never ensembles",
                                 ")")], [T + "test_a_sweep_never_scores_ensembles"]),
    "option_in_spec_hash": (SC, [('               "backtest": dict(self.backtest), "run": dataclasses.asdict(self.run)}',
                                  '               "backtest": dict(self.backtest), "run": dataclasses.asdict(self.run), "ensemble": dict(self.ensemble)}')],
                            HASHES),
    "option_in_settings": (SC, [('               "calibrate": bool(self.run.calibrate)}',
                                 '               "calibrate": bool(self.run.calibrate), **({"ensemble": True} if self.ensemble else {})}')],
                           HASHES),
    # ---- NT-478's new code
    "N1_record_calibration_not_required": (SE, [("        elif calibrated:\n", "        elif False:\n")],
                                           [T + "test_a_record_of_calibrated_members_without_its_calibration_is_refused_by_name"]),
    "N2_member_calibration_dir_not_checked": (SE, [("    if has and not (d / MEMBER_CALIBRATION_DIR).is_dir():",
                                                    "    if False:")],
                                              [T + "test_a_calibrated_member_without_its_own_calibration_is_refused_by_name"]),
    "N3_commit_prefix_not_merged": (ST, [('.startswith(sha) for k in out)', ' == sha for k in out)')],
                                    [T + "test_a_record_of_members_from_different_commits_says_so_in_its_row_and_the_log"]),
    "N4_unwritable_store_raises": (EE, [("        except OSError as exc:      # the out-store cannot be written",
                                         "        except ZeroDivisionError as exc:      # the out-store cannot be written")],
                                   [T + "test_an_out_store_that_cannot_be_written_gives_one_line_and_its_report",
                                    T + "test_scenario_run_prints_its_report_when_its_ensembles_cannot_be_written"]),
    "N5_run_exit_ignores_the_error": (CL, [('return 1 if report.failed or ens.get("failed") or ens.get("error") else 0',
                                            'return 1 if report.failed or ens.get("failed") else 0')],
                                      [T + "test_scenario_run_prints_its_report_when_its_ensembles_cannot_be_written"]),
    "N6_ensemble_needs_config_and_meta": (CR, [('ENSEMBLE_REQUIRED if run_id.startswith("ens-") else REQUIRED', 'REQUIRED')],
                                          [R + "test_a_cited_ensemble_record_needs_its_ensemble_and_result_files_in_git",
                                           R + "test_a_cited_ensemble_record_with_untracked_light_files_fails_and_the_list_stages_them"]),
}


def fresh():
    if MUT.exists():
        shutil.rmtree(MUT)
    MUT.mkdir(parents=True)
    for p in ("src", "tests", "configs", "scripts"):
        shutil.copytree(WT / p, MUT / p, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("pyproject.toml", ".gitignore"):
        shutil.copy2(WT / f, MUT / f)


def apply(name):
    rel, pairs = MUTANTS[name][:2]
    path = MUT / rel
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        assert text.count(old) == 1, (name, old[:70], text.count(old))
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8", newline="\n")


def run(label, tests):
    t = time.time()
    env = dict(os.environ, PYTHONPATH=str(MUT / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
               NT_PREFLIGHT_WORKERS="1")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-n", "0",
                        f"--basetemp={MUT.parent / 'pt_mut'}", *tests], cwd=MUT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    failed = [ln for ln in lines if ln.startswith("FAILED") or ln.startswith("ERROR")]
    summary = lines[-1] if lines else p.stderr[-300:]
    verdict = "KILLED" if p.returncode != 0 else "SURVIVED"
    if label == "baseline":
        verdict = "baseline " + ("green" if p.returncode == 0 else "RED")
    print(f"{label:40s} {verdict:9s} {time.time() - t:5.0f}s  {summary[:110]}")
    for f in failed[:2]:
        print("      ", f[:230])
    sys.stdout.flush()
    return p.returncode


if sys.argv[1:] == ["--check"]:        # every pattern matches once in the worktree's files; no copy, no pytest
    for name, (rel, pairs, *lists) in MUTANTS.items():
        tests = [t for ts in lists for t in ts]
        text = (WT / rel).read_text(encoding="utf-8")
        counts = [text.count(old) for old, _new in pairs]
        missing = [t for t in tests if t.split("::")[1] not in (WT / t.split("::")[0]).read_text(encoding="utf-8")]
        print(f"{name:40s} {counts} {'tests ok' if not missing else 'MISSING ' + str(missing)}")
    sys.exit(0)

LIGHT = ["latest_is_oldest", "sweep_keeps_option", "option_in_spec_hash", "option_in_settings",
         "N1_record_calibration_not_required", "N2_member_calibration_dir_not_checked", "N3_commit_prefix_not_merged",
         "N6_ensemble_needs_config_and_meta"]       # their killers load no TensorFlow (run with NT_BLOCK_TF=1)
args = sys.argv[1:]
if args[:1] == ["--light"]:
    args = ["baseline", *LIGHT]
elif args[:1] == ["--tf"]:          # the whole fast part of both test files first, as the baseline
    args = ["baseline_files", *[n for n in MUTANTS if n not in LIGHT]]
names = args or ["baseline"] + list(MUTANTS)
targets = [n for n in names if n in MUTANTS] or list(MUTANTS)
print("worktree head:", subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(), time.strftime("%H:%M:%S"))
fresh()
for name in names:
    if name == "baseline":          # the killers of the mutants named, unmutated
        run("baseline", sorted({t for n in targets for ts in MUTANTS[n][2:] for t in ts}))
        continue
    if name == "baseline_files":    # the whole fast part of both test files, unmutated
        run("baseline", ["-m", "not slow", "tests/test_seed_ensemble.py", "tests/test_run_evidence.py"])
        continue
    rel = MUTANTS[name][0]
    apply(name)
    code = run(name, MUTANTS[name][2])
    if code == 0 and len(MUTANTS[name]) > 3:     # survived its expected killers: the test NT-478 adds for it
        run(f"  {name} (NT-478's test)", MUTANTS[name][3])
    elif code == 0:     # an unexpected survivor: the whole fast part of its test file(s)
        files = sorted({t.split("::")[0] for t in MUTANTS[name][2]})
        run(f"  {name} (whole file)", ["-m", "not slow", *files])
    shutil.copy2(WT / rel, MUT / rel)
print("end", time.strftime("%H:%M:%S"))
