#!/usr/bin/env bash
# NT-063 / NT-324 / NT-437 (3): the identity check, end to end (Git Bash, from anywhere).
#   bash identity_run.sh <worktree of nt-063> <out dir>
# The base source is HEAD's src/ with the five source files that NT-063's commits change taken from 4ac6b56d^ (the
# commit before NT-063's first one); the script refuses to run when a commit other than NT-063's own changed one of
# them after 4ac6b56d^, since the base would then lose that commit's change too. Both sources are run by
# identity_baseline.py on the same specs (configs/scenarios/*.yaml) and the same stored specs (git ls-tree HEAD runs),
# and identity_diff.py compares them (exit 0: identical).
set -euo pipefail
WT="$1"; OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-C:/Users/Step/miniforge3/envs/nt/python}"
FILES="src/neural_trade/experiments/runner.py src/neural_trade/experiments/scenario.py src/neural_trade/training/trainer.py src/neural_trade/cli.py src/neural_trade/experiments/speed.py"
mkdir -p "$OUT"
cd "$WT"
others=$(git log --format='%h %s' 4ac6b56d^..HEAD -- $FILES | grep -v -E '^[0-9a-f]+ (NT-324, NT-437 \(3\), NT-063|NT-063)' || true)
if [ -n "$others" ]; then echo "another commit changed one of the five files: $others"; exit 2; fi
rm -rf "$OUT/base_src"; mkdir -p "$OUT/base_src"
git archive HEAD src | tar -x -C "$OUT/base_src"
for f in src/neural_trade/experiments/runner.py src/neural_trade/experiments/scenario.py src/neural_trade/training/trainer.py src/neural_trade/cli.py; do
  git show "4ac6b56d^:$f" > "$OUT/base_src/$f"
done
rm "$OUT/base_src/src/neural_trade/experiments/speed.py"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1
echo "HEAD $(git rev-parse HEAD)"
echo "base source: HEAD's src with the five source files of NT-063's commits taken from 4ac6b56d^ ($(git rev-parse --short 4ac6b56d^)); no other commit changed them"
echo "stored specs: git ls-tree HEAD runs, read with git show"
PYTHONPATH="$OUT/base_src/src" "$PY" "$HERE/identity_baseline.py" "$WT" HEAD "$OUT/identity_base.json"
PYTHONPATH="$WT/src" "$PY" "$HERE/identity_baseline.py" "$WT" HEAD "$OUT/identity_branch.json"
"$PY" "$HERE/identity_diff.py" "$OUT/identity_base.json" "$OUT/identity_branch.json"
