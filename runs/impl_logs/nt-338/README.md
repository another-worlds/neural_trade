# NT-338 implementer logs

The follow-ups of NT-325's preflight knob census (BACKLOG NT-338, criteria 1-7). Branch `nt-338` from `remediation/plan`
6258bd30. The base runs used a detached worktree at 6258bd30 (`D:/Разобрать/nt/nt_338_base`), the new runs the `nt-338`
worktree; both on this machine (32 logical CPUs, CPU only: `CUDA_VISIBLE_DEVICES=-1`). Every timing states the machine
load measured next to it; other agents (NT-355, NT-370) were working at the same time.

| file | what |
|---|---|
| `golden_base_6258bd30.log` | criterion 7: `scripts/golden_run.py verify tests/fixtures/golden_nt312.npz --setup wide` on the base: 466 arrays, `golden_equal: true` |
| `census_cost_base.log`, `census_cost_new.log` | criteria 1 and 6: `D:/Разобрать/nt/nt_338_scratch/cost_probe.py` at `configs/default.yaml`, 5 workers: each subprocess timed side by side (the knob shards' knob lists show shard 0 with 7 knobs on the new tree, 8 on the base), then `run_census` cold (the knob census alone, then with the maths) and cached, and every knob's row. 12:27-12:30, an NT-370 scenario run and an NT-355 targeted test file active. New: knob census alone 22.9 s cold (CPU 13-14%), with the maths 37.1 s, cached 0.01 s, no finding; LAMBDA_VAC, LAMBDA_IFE and RHO_MAX now `effect` at `activated_loss` (30 effect, 6 declared inactive, 3 exempt). Base: 25.5 s (CPU 54% falling to 19%), 34.6 s with the maths |
| `census_cost_interleaved.log` | criterion 1: `D:/Разобрать/nt/nt_338_scratch/interleaved_cost.py`, base and new interleaved in fresh processes and caches, the CPU load sampled before each run and the other `nt` processes listed. Knob census alone, round 1 (CPU 15-18%): base 21.0 s, new 21.7 s. From round 2 NT-355's full fast suite ran: base 20.6 / 31.8 s, new 30.9 / 32.4 s. With the maths, all under that suite (CPU 41-53%): base 60.8 / 65.3 / 62.2 s, new 65.4 / 84.2 / 58.7 s |
| `hinge_mutations.log` | criterion 2, base against new (`D:/Разобрать/nt/nt_338_scratch/hinge_mutations.py`): the code stops reading one hinge knob at a time (LAMBDA_VAC's threshold fixed, RHO_MAX fixed, the IFE weight fixed, the Casimir weight fixed) on the tests' tiny config. Base: no finding for any of the four (the dead knob reads `declared_inactive`). New: each is one `no_effect` finding on exactly its knob, and the other three still show their effect (`activated_loss`, Casimir at `loss`) |
