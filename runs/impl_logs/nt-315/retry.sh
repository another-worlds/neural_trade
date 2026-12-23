#!/usr/bin/env bash
# NT-315: retry a gated job until the gate says GO (each gate call waits up to 540 s), at most $TRIES times.
# Usage: retry.sh <tries> <script> <args...>   (the script exits 3 on a gate timeout)
tries=$1
shift
for i in $(seq 1 "$tries"); do
  bash "$@"
  code=$?
  if [ "$code" -ne 3 ]; then
    echo "attempt $i: exit $code"
    exit "$code"
  fi
  echo "attempt $i: gate busy, retrying"
done
echo "gave up after $tries gate timeouts"
exit 3
