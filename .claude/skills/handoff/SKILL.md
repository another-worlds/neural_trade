---
name: handoff
description: End a neural_trade session cleanly so the next session can continue without the owner repeating anything - record new owner rules, update the backlog, decisions and roadmap, rewrite docs/STATUS.md, commit, push and check CI. Use at the end of every session, when the owner says "wrap up", "handoff", "stop here", or before the context runs out.
---

Write the handoff. The next session starts from these files and nothing else.

In the tactical session (checkout `D:/nt/nt_tactical`, D-062) do not use this skill: follow
`docs/TACTICAL.md` "Session start and end" (the journal's Handoff section, never STATUS).

1. **Owner rules:** did the owner state a rule, preference or correction in this session? Record each
   one where future sessions read it (OPERATING_MODEL "Keeping the instructions current"). Did the
   owner answer questions (a Q&A)? Write or extend the record `docs/qa/<date>-<topic>.md` (the
   owner's words verbatim where they go beyond the offered options), and put each decision it
   settles into DECISIONS, citing the record.
2. **Open PRs** from remote sessions (D-033): each is integrated, or STATUS says where it stands.
   **Backlog** (`docs/BACKLOG.md`): every item touched gets its status (`done` with evidence: commit,
   run id, tests, QA verdict; `blocked` with the reason and evidence; `in-progress` with where it
   stands; `dropped` with the reason). New findings become items with priority, role and criteria.
3. **Decisions** (`docs/DECISIONS.md`): append any decision made, with context and evidence.
4. **Roadmap** (`docs/ROADMAP.md`): update a milestone's status if it moved.
5. **Status** (`docs/STATUS.md`): rewrite it (not a diary), under about 80 lines:
   - the date, the branch, the last commit, and CI on the pushed head (run id and result);
   - the state in a few lines (what works, what does not, headline numbers with run ids);
   - done this session (commits, run ids);
   - in progress / blocked (with the reason); long jobs still running, sweeps included (the stated
     GPU budget and the used part, how to check and resume them);
   - **Waiting for the owner:** new questions with options, a recommendation and the date asked
     (none that `docs/qa/` or DECISIONS already answer); questions already asked stay as one line
     each. Keep the `- **<id>** (<date asked>)` lines under "Live" and "Parked": the hub's «Вопросы»
     tab is built from them and the hub build fails when `docs/hub/content.py` `QUESTIONS` differs (D-077);
   - **Next:** the next item(s) in the pick order of OPERATING_MODEL (priority, then ROADMAP
     "Order"), for the implementer slot and the experimenter slot.
6. **Project hub** (owner, D-075): follow [docs/hub/README.md](../../../docs/hub/README.md) "At the end of every
   session": board snapshot, Sheet sync (owner edits merged first), `content.py` for what the session changed, rebuild,
   republish to the same links without asking, the Stack doc if the architecture or a comparison changed.
7. **Commit and push:** `git status` must show no modified tracked files you did not mean to commit;
   the light files of this session's new runs are committed by path
   (`scripts/check_run_evidence.py --list-untracked` for cited runs; CLAUDE.md start step 2), and
   heavy run files stay ignored. Stage by path, commit
   ("Handoff: <date> <one-line summary>"), `git push origin remediation/plan`, then check CI on the
   pushed head (RUNBOOK "CI") and put the result in STATUS if it changed.
8. Tell the owner in a few lines: what was done, how many questions wait for them (with any new one
   spelled out), and what comes next.
