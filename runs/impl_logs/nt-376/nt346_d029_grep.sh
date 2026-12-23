#!/usr/bin/env bash
# NT-346, D-029: who uses tests/fixtures/nt340_probe_values.json (run in the worktree, after the test rewrite)
cd "D:/Разобрать/nt/nt_376"
git rev-parse HEAD
for pat in nt340_probe_values probe_values.json; do
  echo "\$ git grep -n $pat -- . ':!runs/impl_logs/nt-376'"
  git grep -n "$pat" -- . ':!runs/impl_logs/nt-376'
  echo "(exit $?)"
done
echo "\$ grep -rn nt340_probe_values .github configs notebooks scripts src tests"
grep -rn nt340_probe_values .github configs notebooks scripts src tests
echo "(exit $?)"
