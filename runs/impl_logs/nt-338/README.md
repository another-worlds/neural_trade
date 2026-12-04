# NT-338 implementer logs

The follow-ups of NT-325's preflight knob census (BACKLOG NT-338, criteria 1-7). Branch `nt-338` from `remediation/plan`
6258bd30. The base runs used a detached worktree at 6258bd30 (`D:/Разобрать/nt/nt_338_base`), the new runs the `nt-338`
worktree; both on this machine (32 logical CPUs, CPU only: `CUDA_VISIBLE_DEVICES=-1`). Every timing states the machine
load measured next to it; other agents (NT-355, NT-370) were working at the same time.

| file | what |
|---|---|
| `golden_base_6258bd30.log` | criterion 7: `scripts/golden_run.py verify tests/fixtures/golden_nt312.npz --setup wide` on the base: 466 arrays, `golden_equal: true` |
| `hinge_mutations.log` | criterion 2, base against new (`D:/Разобрать/nt/nt_338_scratch/hinge_mutations.py`): the code stops reading one hinge knob at a time (LAMBDA_VAC's threshold fixed, RHO_MAX fixed, the IFE weight fixed, the Casimir weight fixed) on the tests' tiny config. Base: no finding for any of the four (the dead knob reads `declared_inactive`). New: each is one `no_effect` finding on exactly its knob, and the other three still show their effect (`activated_loss`, Casimir at `loss`) |
