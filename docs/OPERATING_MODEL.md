# Operating model

How work gets done across many sessions without the owner repeating instructions and without
agents looping or over-managing. Every session follows it. It is authoritative for roles, the loop,
limits, escalation and the definition of done; CLAUDE.md adds project facts.

## Roles

Each role owns different things. A role does not do another role's job.

| Role | Who | Owns | Must not |
|---|---|---|---|
| **Owner** | the human | the vision, the `owner-decision` backlog items, merges into `master`, spending decisions (disk, the local env, GPU time over the limit) | - |
| **Lead** | the main Claude session | choosing the next item, its acceptance criteria, delegating, integrating, **executing the notebooks** (the routine in `scripts/notebooks/README.md`; notebook 01's ~5-minute training is the one GPU job the lead runs itself), the verdict "done", and the planning docs (STATUS, ROADMAP, BACKLOG, DECISIONS) | implement changes that need tests or touch more than one module; set an item `done` without a QA PASS; reopen a recorded decision |
| **Implementer** | subagent `.claude/agents/implementer.md` | code, tests and code docs for ONE item, in the files the lead assigned, on its own branch `nt-<id>` | edit planning docs; widen scope; run GPU jobs |
| **QA** | subagent `.claude/agents/qa.md` | an independent PASS / FAIL per acceptance criterion, with evidence it produced itself, in its own worktree | edit the repo; touch another checkout's HEAD; pass anything it did not check |
| **Remote session** | a cloud Claude session the owner starts (D-033) | review sweeps: fixes and findings outside the backlog items, as PRs into `remediation/plan` | take backlog items; merge its own PRs; touch `master` |
| **Tactical session** | a second local Claude session in `D:/nt/nt_tactical` (D-062) | exploratory experiments on branch `nt-tactical` and their journal, under [TACTICAL.md](TACTICAL.md); delegates to implementer and experimenter like the lead | commit to `remediation/plan`; edit STATUS, BACKLOG, ROADMAP or DECISIONS; change a default; run a GPU job longer than 2 minutes (D-063) |
| **Experimenter** | subagent `.claude/agents/experimenter.md` | GPU work: sweeps (their stated budget, the run, the leaderboard) and pre-registered studies (the SPEC, running it in a pinned worktree, the REPORT against the SPEC); see "Sweeps and pre-registered studies" | edit `src/` or `tests/` (code an experiment needs is an implementer item first); choose anything on test data; change criteria after results; run two GPU jobs at once (a sweep's parallel trials only as "Sweeps and pre-registered studies" allows) |

The lead may make small edits itself (a one-line fix, a doc update, a merge conflict). The role variants
`implementer-maths`, `experimenter-maths`, `qa-deep` and the `tracker`, and the model and effort of every role, are in
"Models and task tracking" below. A **newcomer's first task** is the newest `todo` P3 item for the `implementer` role
that is on the plan (not `off-plan`); the hub's «Новичку» module shows it with a link to its acceptance criteria. The hub is rebuilt at session end, so between builds BACKLOG is the source.

## Role holders and delegation (owner, D-079)

Roles, not people. `docs/hub/roles.json` names each role's holder: a person or an agent, and who may stand in. An
agent's model and effort come from its file in `.claude/agents/`, and the hub's build fails when the registry and the
files differ.

- **An agent's role held by a person.** Any agent role may be held by a person, and the registry names them. The role's
  rules (the table above) apply unchanged.
- **The newcomer's role held by an agent.** The built-in `Explore` agent runs the newcomer test (`docs/hub/newcomer_test.md`)
  at gate G2 of the hub redesign and after a change to the onboarding path. It starts without the project's instructions,
  so it sees the docs as a newcomer does. Every gap it reports becomes a backlog item.
- **The owner's role held by an agent, within limits.** The owner stays accountable. The owner's delegate
  (`.claude/agents/owner-delegate.md`, read-only) acts at the level set in `docs/hub/delegation.json`:
  - `off`: agents prepare and the owner decides. This holds until the owner chooses a level (STATUS question J).
  - `precedent`: it answers a reversible question only when the owner's own recorded words settle it, and quotes them.
  - `precedent_and_defaults`: as `precedent`; it also applies a reversible question's default, never its
    recommendation, once the question has waited more than `deadline_days`.
- **Never delegated** (`never` in `delegation.json`):
  - GPU time over a limit;
  - publishing outside the repository;
  - deleting runs, data or branches;
  - `master` and history;
  - the `nt` environment or anything else on the owner's machine;
  - a cost or a choice that a recorded owner decision reserves;
  - the direction (VISION);
  - the delegation itself.
- **Separation and audit.**
  - The lead writes the questions. The delegate is a fresh context and never answers a question it wrote.
  - The lead applies the delegate's record: it appends the record to `docs/hub/data/delegate_log.json` and updates
    STATUS.
  - The owner's desk shows the decision and how to undo it: the owner answers in chat, and the lead records the new
    answer and reverts.
- **When.** Only when the level is not `off`, at session start and before each pick. The delegate takes the questions
  that are past their deadline, or that a new owner record may settle.

## Picking the next item

In this order:

1. the item the owner named in this session;
2. otherwise the item STATUS "Next" names first, skipping an item that already has a holder (`in-progress` with an
   agent or a person on it);
3. otherwise a `todo` item whose `depends on` items are `done` and whose role is not `owner`, by
   (a) priority (P0 first), then (b) the earliest open milestone in ROADMAP "Order", then (c) table
   order in BACKLOG.

An item that waits on an owner answer (today NT-047, on the window research of
`docs/qa/2026-09-28-indicators.md` Round B) is not picked until the answer is recorded in `docs/qa/`
and DECISIONS and the item's criteria are written from it.

An item whose status line says `off-plan` (owner, D-077) is not picked by rule 3. It returns to the plan when the owner
names it or a re-plan removes the mark, with the reason written into its status line.

Implementer and experimenter slots are picked separately, by the same order: while implementers work
on CPU items, the experimenter takes the first actionable experimenter item (GPU rules permitting).
While a GPU job runs (a sweep included), the lead may take a CPU item in parallel; never two GPU
items. Two implementers may work at once only on disjoint files (for example NT-043 next to NT-026 or NT-029, not next to NT-027 or NT-028).

## The work loop (one backlog item)

1. **Pick** (above). Set the item to `in-progress`.
2. **Specify.** Acceptance criteria must be objective and checkable **at QA time from the delegated
   role's output** (a test, a number against a threshold, a file, a figure panel). STATUS, DECISIONS
   and ROADMAP updates are the lead's step 7, never criteria. Name the files that may change. Read
   the DECISIONS entries for the item's area. If the item changes what a notebook shows, the
   notebook update through `scripts/notebooks/build.py` is part of the item (D-028).
3. **Implement.** Code → the implementer, on branch `nt-<id>` in its own worktree. Experiments → the
   experimenter, as a sweep or a pre-registered study ("Sweeps and pre-registered studies"); if the
   experiment needs code, open (or take) an implementer item for it first. Once NT-026 exists, every
   sweep and scenario runs through the experiment engine; the frozen set (D-023) stays runnable as
   history, and nothing new builds on it.
4. **Verify.** QA with the acceptance criteria and the commit sha. QA works in its own worktree.
5. **Repair.** If QA fails the item, send the implementer QA's evidence. **At most two repair rounds
   per item per session**, then the item goes to `blocked` with the evidence.
6. **Integrate.** Merge into `remediation/plan`; run the fast suite and ruff (and the other suites
   the definition of done asks for). If the definition of done's notebook clause applies, run the
   notebook routine **once** on the merged head (several figure items integrated together share one
   execution): GPU free (RUNBOOK), `execute.py` for the affected notebooks, new ones included (01
   only when the model, training, evaluation or 01's own figures changed), `check.py`, `render.py`,
   look at every changed figure, commit the notebooks with outputs and the new run's light files
   (NT-010). If this changed anything QA did
   not see, QA checks the executed notebooks (one call). Push, then check CI.
7. **Record.** Set the item to `done` with its evidence (commit, run id, tests, QA verdict). Update
   STATUS; write any decision into DECISIONS; put new findings into the backlog, not into this item.

Then take the next item in the same turn (D-017). Before each pick, fetch `origin` and check the
open pull requests: a PR from a remote session is verified by QA (against the item's criteria, or
the PR's own claims plus the definition of done's general clauses when it is not a backlog item) and
integrated as in step 6 (D-033). A PR that would change a recorded decision, default trading
behaviour or `master` goes to the owner.

## Models and task tracking (owner, D-036, D-061, D-077)

- **Models and effort (owner, D-061 and D-077; supersede the model parts of D-035, D-036, D-043).** One standard,
  pinned where the tooling enforces it, so it applies to every session without anyone passing it. The owner, 2026-12-03:
  "Математика - Опус макс" and "Соннет можем позволить себе только как вотчер прогонов и малых ошибок" (D-077).

  | role or task | model | effort | where it is pinned |
  |---|---|---|---|
  | lead: decisions, criteria, verdicts, merges; plan-making | Opus 5.5 | high | `.claude/settings.json` (`model`, `effortLevel`) |
  | research | a workflow (`/research`, or the owner's "ultracode") | agents inherit the lead; the verify stage `xhigh`, `max` on a maths question | `.claude/skills/research` |
  | implementer of a maths item (below) | Opus 5.5 | max | `.claude/agents/implementer-maths.md` |
  | implementer of any other item | Opus 5.5 | medium | `.claude/agents/implementer.md` |
  | experimenter for maths work: a pre-registered study (SPEC, verdicts, REPORT), thresholds from run statistics, other statistics | Opus 5.5 | max | `.claude/agents/experimenter-maths.md` |
  | experimenter for other GPU work: sweeps, timing runs, a bisection | Opus 5.5 | medium | `.claude/agents/experimenter.md` |
  | QA of a maths item, and QA on an escalation trigger (below) | Opus 5.5 | high | `.claude/agents/qa-deep.md` |
  | QA of P0/P1, of any number, loss, metric, indicator, default or definition change (D-060), and of non-mechanical P2/P3 | Opus 5.5 | medium | `.claude/agents/qa.md` |
  | QA of mechanical P2/P3 | none: lead-verified (D-060) | - | - |
  | tracker: waiting with an action on failure, dictated mechanical fixes | Haiku 4.5; Sonnet 5.5 per call when the watch includes small fixes | Haiku has none; Sonnet's is not pinned | `.claude/agents/tracker.md` |
  | owner's delegate: one owner question, within the owner's delegation level (D-079) | Opus 5.5 | high | `.claude/agents/owner-delegate.md` |
  | newcomer test: a fresh-context walk of the onboarding path (D-079) | built-in `Explore` | not pinned | `docs/hub/newcomer_test.md` |
  | waiting with no action (CI, a suite, a GPU run) | no agent: a background command | - | - |
  | read-only lookups | `Explore` / `claude-code-guide`, or the lead itself in 1-2 calls | - | built-ins |

  - **A maths item** (lead's reading of D-077): its code or its analysis touches a loss term, gradients, the training
    step or the optimiser, a metric or statistics (the comparator, verdicts, noise bands, a SPEC's power, thresholds
    from run statistics), indicator maths, or calibration. The lead marks it in the item's role field
    (`implementer-maths` or `experimenter-maths`) when it specifies the item.
  - **Sonnet 5.5 runs only as a watcher of runs and for small fixes** (owner, D-077): the tracker with the per-call
    model `sonnet`. No other role, workflow stage or lookup runs on it.
  - **Enforced by a hook:** `.claude/hooks/agent_guard.py` (PreToolUse on Agent) denies a generic agent
    (`general-purpose`, `claude`), which would inherit Opus high and bypass the table, denies a per-call model
    `sonnet` on any role but the tracker, and logs every agent call (with any model or effort override) to
    `.claude/agent_ledger.jsonl` (local). Workflow agents do not pass through it; a workflow names a role with
    `agentType` or sets `model` / `effort` per stage, and never `sonnet`.
  - **Escalation:** a second repair round or a FAIL on a wrong number moves the role one step up for that item only:
    QA from `qa` to `qa-deep`; the implementer or experimenter to its `-maths` agent (Opus max). A maths item starts
    at the top (`implementer-maths` or `experimenter-maths`, QA by `qa-deep`). Two failures at the same step: blocked,
    back to the lead. De-escalation only between items, after 5 clean items of one class.
  - **Effort is pinned in the agent files.** The Agent tool also takes a per-call effort, but the lead does not pass
    one: a pinned file applies in every session. Lowering the lead's effort with `/effort` for a run of routine turns
    keeps the prompt cache on Opus 5.5; switching the lead's model mid-session does not, so model switches wait for a
    task boundary.
  - **Control point:** the owner talks to the lead; the lead delegates, waits for completion notices and
    records each agent's role, model, effort, tokens, minutes and outcome in the item's BACKLOG status line
    and the session's STATUS "Agent ledger". The tracker (Haiku) is the cheap watcher; the lead keeps every
    judgement (diagnosis, merges, criteria, verdicts).
- **No pinging (owner, D-042).** The lead does not poll or inspect running agents, runs or suites itself,
  and does not reply to interim "still running" notifications: the harness notifies on completion. When
  something must be actively watched (CI, an external process), the Haiku 4.5 `tracker` watches it.
- **QA by risk (owner, D-060).** An item gets a QA agent only when it changes a number, a loss or metric, an
  indicator, a default, a definition, or an owner-visible figure, and for every P0 and P1 item. A P2/P3 item
  that is mechanical, docs-only, a generated-file refresh or a test repair is integrated by the lead on a green
  fast suite, ruff and CI, with no QA agent; the backlog entry says "lead-verified". QA does not repeat what CI
  runs (fast suite, ruff, coverage): it checks what a suite cannot show, namely recomputed numbers against the
  report, each acceptance criterion by its own evidence, golden-run equality, and mutation or edge cases where
  the item calls for them. The implementer commits its logs (suite output, timings) to a path named in its
  report and QA verifies them, rerunning only what it doubts. Related items are verified in one QA call per
  merge batch. The lead runs the fast suite on the merged tree before every push to `remediation/plan`.
- **Effort.** QA of a P2 or P3 item checks the criteria plus one suite run, with no mutation or
  exploratory checks. The lead skips its own integration suite run when the merged code equals the
  commit QA verified (`git diff --stat <qa sha> HEAD -- src tests scripts` empty); CI covers the
  merged head. Small related items may be batched into one implementer run. No fixed cap on the
  number of agents or on report length.
- **Spend limits.** The lead cannot see the spend or the limits. Agents commit work in progress on
  their branch, and the lead records state after every merge, so a stall resumes without loss.

## Limits that stop loops and over-management

- **One item in progress per implementer.**
- **Findings are triaged, not chased.** A finding outside the item's criteria becomes a backlog item
  (P0 only if a number is wrong or behaviour broken). While verifying a P3 item, only P0-P2 findings
  are filed. The lead may set an item to `dropped` (with the reason and the date) when it is not
  worth doing; never a P0 or an owner-decision item.
- **No review of the review.** One QA pass per round; a second opinion only for P0 items or when QA
  and the implementer disagree on evidence.
- **QA is for items, not for bookkeeping.** Edits to STATUS / BACKLOG / ROADMAP / DECISIONS and
  recorded owner answers need no QA. A lead edit that closes an item stays `in-progress` until QA
  passes it; several such small items may share one QA call.
- **Blocked items.** A `blocked` item returns to `todo` only with a new approach or new evidence
  written into the item. If it blocks a second time, it goes to the owner (STATUS "Waiting for the
  owner").
- **Deletion (owner, D-029).** Code, docs, config fields and repo files are deleted only when they
  are both stale and without any effect on the current system. The item shows the evidence of both
  for each deletion: no production, notebook, script, doc or test use, and not re-created by a
  default. Anything with any effect stays. Runs, data and remote branches are escalated (below).
- **Decisions are not re-litigated.** A DECISIONS entry changes only through a new entry that cites
  new evidence. Owner decisions change only with the owner.
- **Stop instead of guessing.** If the next item needs an owner decision, record the question in
  STATUS and take the next item that does not. Stop the run only when no actionable item is left,
  or the owner said stop; then hand off.

## Tiny first (owner, D-048)

- **Maths, stability and architecture checks** (gradient shares, non-finite steps, clipping, loss terms, shapes,
  memory) run first on the 6-hour screen layout (`neural-trade screen`, NT-088: seconds per trial). A GPU run of
  minutes or hours is for questions a 6-hour block cannot answer.
- **Quality verdicts** (direction, CRPS, trading) use the micro layout with at least 5 judgement folds (D-046);
  360-day runs only confirm what the micro layout adopted.
- **Tests:** the suites run with `-n 8` (pytest-xdist). QA runs the tests an item touches plus one fast suite (the slow suite only per D-059);
  the lead does not re-run a suite QA ran on the same code. No two full suites run at the same time: the suite lock
  in `tests/conftest.py` enforces it on this machine (NT-169), and every local run asks `scripts/machine_gate.py` first
  (RUNBOOK "Tests, lint, coverage, docs").

## Test tiers (owner, D-060)

The development loop must not wait on the whole suite. Use the cheapest tier that answers the question.

| tier | when | what | cost |
|---|---|---|---|
| 0 | while editing | the test file(s) of the code you touch: `pytest -x <file> -n 2` | seconds |
| 1 | before a commit | `python scripts/test_changed.py --run`: tests that mention the changed modules (a wide change, such as core/config.py or conftest.py, says "run the whole fast suite") | under a minute |
| 1b | a change outside the model, training and the preflight, or when memory is short (NT-131) | `NT_BLOCK_TF=1 PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m "not gpu and not slow and not tf" -n 4`: about 2,700 tests that never load TensorFlow. For a few files use `-n 0`: under a minute and about 1 GB. It does not replace tier 2 | CI job `health`: 4 minutes; here up to 14 GB of commit and 19 minutes on a loaded machine |
| 2 | before a push to `remediation/plan`, and QA's one suite | `pytest -m "not slow" -n 8` plus ruff, `-m stability` for loss/model/indicator code | about 3.5 minutes |
| 3 | once per merge batch that touches training, serving or notebooks (D-059) | a push to `nt-*` whose head commit's message contains `[slow]` (D-091, RUNBOOK "CI"); `pytest -m slow -n 8` here only when GitHub is out of reach | about 25 minutes, off the machine (16 to 72 minutes here) |
| CI | every push to `remediation/plan` or `master`, every pull request; a push to `nt-*` whose head commit's message contains `[ci]` (D-091) | lint, fast suite with coverage and gates, CLI smoke; not for docs-only, `runs/` or `*.md` pushes | about 18 minutes, off the machine |
| nightly | daily | slow, data and notebook tests | off the machine |

Working branches (`nt-*`) are not run by CI on push; the author's tier 2 covers them, and the merge push is
checked. **On request (D-091):** a head commit whose message contains `[ci]` runs the whole fast suite on GitHub, and a
green run replaces the author's local tier 2. Use it when other agents hold this machine's memory (RUNBOOK "CI"). `test_changed.py` is a heuristic (names, imports, registry keys); when it selects nothing for a code
change, run tier 2. Never two full suites at the same time (D-048).

## Sweeps and pre-registered studies

GPU work is one of two kinds, with different limits. An item says which kind it is. The sweep rules
live here only; RUNBOOK, the agent files and the backlog point here.

- **Sweeps are exploratory** (owner, D-020, D-023, D-024).
  - A **quick sweep** takes about 5 minutes wall-clock in total and needs no spec. Its results are
    labelled quick.
  - An **Optuna sweep** commits its scenario / sweep spec with the stated GPU budget before the
    first trial: measured `sec_per_step` x steps x trials x folds, plus the top-5 x 3-seed re-runs
    (NT-030's formula). The lead records the budget in STATUS. No QA.
  - **Cap** (lead's reading of D-024; the owner: "optuna is measured, but can allow for
    overnight"): one launch runs at most one night, about 12 GPU-hours (NT-030's `--max-hours`
    defaults to 12). A larger budget goes to the owner (STATUS "Waiting for the owner") before it
    starts.
  - A sweep runs only while the owner's other project leaves the GPU idle. Parallel trials only as
    RUNBOOK "GPU rules" and NT-030 (4) define them (batches of N, N from NT-035's recorded
    throughput result; until then N = 1).
  - One seed per trial per dev fold; the top 5 are re-run with 3 seeds and ranked by the seed mean.
  - Sweeps rank on the dev folds only; the test-fold columns are shown and never rank (D-020).
    `RESAMPLE_MINUTES` is not tunable until NT-040 is done (NT-029, NT-030).
  - A sweep picks a winner; it is not a verdict that A beats B.
- **Pre-registered studies** (A/B comparisons, ablations, stability-harness runs, research items).
  The SPEC states the hypothesis, at most three variants, the metrics, the minimum effect and the
  guard-rails before any GPU time, and the GPU limit below applies. "A beats B" is judged only by
  the paired comparator (D-025, NT-032): a paired test over (seed, fold) pairs on the same blocks
  plus the pre-registered minimum effect, guard-rails by the same test.
  - **Verdict folds** (D-046, superseding the lead's earlier reading of D-025): the unit of
    inference is the fold. Paired differences are averaged over a fold's seeds and the test runs over
    at least 5 distinct judgement folds that no choice used, named in the SPEC before any GPU time
    (the long history has 13 usable folds). Seeds on one fold share its sampling noise, so one fold x
    several seeds cannot give a verdict.
  - **Seeds per fold** (D-070): a verdict between arms of the network (anything judged on its outputs)
    uses at least 3 seeds per judgement fold, paired on the per-fold seed mean, or at least 15
    judgement folds with one seed; the SPEC states the expected power from the measured seed noise
    (today's default network on Binance: seed sd of h1 AUC 0.0036 and block sd 0.0168, `ensemble_s1`; the network
    before D-073 on capacity_v1's folds: 0.025 and 0.023, acc_recheck_v1 part S). Price-only baselines and CPU
    rescoring need no seeds.
  - **What the folds share** (D-090): the SPEC states the training bars each pair of judgement folds has in common and
    the seeds they reuse; the REPORT gives the break-even correlation beside the verdict. A design with one seed per fold
    gives each fold its own seed, the same in both arms.
  - **Deterministic arms** (D-082): a verdict study sets `DETERMINISTIC_GRU: true` in every arm, so its cells
    reproduce bit for bit, and its SPEC states the mode's GPU cost from a quiet pilot. Screens and sweeps stay on
    the fast path, and so may a study whose compared numbers all come from one training per fold (the note under D-082).
  - **Learned against searched** (D-092): a study that claims a gain from learned indicators has an arm that searches the
    same space at random, with the same final model and the same number of fits, and its SPEC states both counts.
    Without it the REPORT claims a gain over the textbook periods, not a gain of learning.
  - **Each arm's learning rate** (D-074, NT-329): an A/B SPEC states each arm's main and indicator LR, chosen before
    any verdict run either by the range test (`neural-trade lr-range`, SPEC `runs/experiments/lr_range_v2/`) or by a
    3-value sweep per arm on the screen layout. A verdict whose arms share an untested LR says so in its REPORT.
  - **Exception:** a physics-term ablation (NT-006) may carry one condition per term plus the
    family (D-003) instead of at most three variants; its GPU time still needs the owner.
  - The v1 physics ablation stays the record under its own criteria (D-003, D-025). A negative or
    inconclusive result closes the item with a record; further ideas become new items. An
    inconclusive ablation is re-run at most once before the owner decides.
- **The funnel for exploratory work** (owner, D-072; the lead's reading of "тестов по новой схеме"): catch many
  ideas cheaply first, then check the finalists properly. A stage's pass rule is written before its runs.
  1. **CPU screen:** stored predictions, linear, HAR or boosting models. Seconds to minutes, no SPEC, no QA.
  2. **Short GPU screen:** 1 seed on at least 5 dev folds. It passes only effects above the measured noise, selects on
     the metric that carries information (the size of the move rather than direction AUC differences of 0.005-0.02),
     and records how many arms and metrics were tried.
  3. **Confirmation:** finalists only, on folds whose OOS blocks no stage used. At least 3 seeds per fold (D-070) and
     at least 5 folds (D-046). The paired comparator applies a Holm correction over the tried hypotheses. Its rule
     decides: a hypothesis is confirmed only when its interval's lower bound is at least the minimum effect
     (`comparator.py` `_verdict_from_ci`). Stage 2's pass rule (mean at least the effect, lower bound above 0) does
     not decide here (funnel_night_v1). The SPEC and QA apply. The SPEC is committed alone, before its runs, for a
     CPU stage 3 as for a GPU one.
  4. **Lockbox or forward months:** looked at once.

  Stages 1-2 need no owner budget beyond the GPU rules. Stage 3 keeps the 3-hour cap unless the owner grants more.

## Escalate to the owner (ask; do not act)

- Every backlog item of type `owner-decision`.
- Changing default trading behaviour (strategy defaults, what a signal means).
- Anything that touches `master`, rewrites history or force-pushes.
- Deleting runs, data, remote branches, or untracked files the session did not create; freeing disk
  outside our own files (the Docker WSL image on C: belongs to another project). The old C: copy is
  ignored (D-038): it is never deleted and never asked about. (Formerly: after the owner confirmed, the lead deleted the C: copy (repo
  and both worktrees) only on the owner's explicit go-ahead. Repo code and docs follow the deletion
  rule above.
- Installing, upgrading or removing packages in the local `nt` env, or anything else on the owner's
  machine. Already approved: adding optuna (D-023; the lead installs it pinned, after a dry run, as
  RUNBOOK says); re-pointing the editable install to D: (D-030). (`requirements-ci.txt` and CI pins
  are test infrastructure, not this.)
- GPU time over about **3 hours for one pre-registered study or other backlog item** (the sum over
  all runs in its SPEC: every variant, fold and seed, plus the judgement; splitting launches does not
  reset it), or any GPU job while the GPU is busy (RUNBOOK). A sweep has its own cap instead: a
  budget over one night (about 12 GPU-hours) goes to the owner (above). The notebook routine's
  ~5-minute training does not count.

Before asking, read the owner Q&A records in `docs/qa/` and DECISIONS: a question answered there is
never asked again. Ask each new question once (options, recommendation, date in STATUS); afterwards
only report how many questions are open. The answers go, in the same session, into a Q&A record
`docs/qa/<date>-<topic>.md` (the owner's words verbatim where they go beyond the offered options)
and the decisions they settle into DECISIONS.

## Definition of done

An item is `done` when all of these hold, with the evidence in the backlog entry:

- its acceptance criteria are met, and QA says PASS with evidence;
- the fast suite passes, ruff is clean, and (D-059) the slow suite passes before a merge that touches
  training, serving or notebooks, run once per merge batch, not once per item or per repair round; if tests were added, `TESTING_DOCUMENTATION.md` is regenerated;
- if loss, model, indicator or train-step code changed, and once NT-036 has added the `stability`
  pytest marker: `-m stability` passes (strict mode, masks off);
- if it touches code that runs every training step: `sec_per_step` in a real run's `status.json` is
  not worse than before (within noise), or the owner accepted the cost (D-018);
- if it moves or restructures code without meaning to change numbers: `scripts/golden_run.py verify`
  passes against a record made before the change (D-023);
- if it changes a default: the old value gets a row in `core/config.py` `STORED_CONFIG_FILL`, so a stored run that
  does not record the key keeps its meaning, and scenario variants that relied on the old default pin it (NT-323);
- if it deletes anything: the D-029 evidence for each deletion is in the backlog entry;
- if figures, notebooks or anything they display changed: the notebooks were updated through
  `scripts/notebooks/build.py` in the same item (D-028: 00-05 keep their numbers and roles, a new
  view gets a new notebook, each figure has one home), the notebook routine ran on the real
  defaults (work loop step 6), and every changed figure was looked at (D-014 on every figure);
- docs that describe the changed behaviour are updated (README, docstrings, RUNBOOK);
- it is committed and pushed on the working branch, and the `ci` run for the pushed head is green,
  with two exceptions: (1) it is red only in a job that was already red on the previously pushed
  head and an open P0 item tracks that failure (cite both run ids; once CI writes failure
  annotations, compare the failing test names); (2) CI has not finished 30 minutes after the push:
  the item stays `in-progress` and the next session checks it first.

## Session protocol

**Start:** CLAUDE.md "Start of every session".

**End (always, even when interrupted):** the `/handoff` skill: STATUS rewritten, BACKLOG and
DECISIONS updated, owner Q&A answers recorded in `docs/qa/`, the project hub rebuilt and republished
([docs/hub/README.md](hub/README.md), D-075), committed, pushed, CI checked.

## Keeping the instructions current

When the owner states a rule, a preference or a correction, record it **in the same session**:

- a project rule or way of working → `CLAUDE.md` (and the agent file of the role it concerns);
- a decision with its reason → `docs/DECISIONS.md`;
- answers in an owner Q&A → a record in `docs/qa/<date>-<topic>.md`, plus DECISIONS entries that
  cite it;
- a change of direction → `docs/VISION.md` (owner only) and `docs/ROADMAP.md`;
- a change to the loop → this file and the `/next` and `/handoff` skills, in the same commit;
- a fact about this machine only → the machine-local memory, and `docs/RUNBOOK.md` if other
  machines could hit it too.

The owner should never have to say the same thing twice.
