# Standards input for the hub vision board: scope (written before any agent runs)

The owner's request (2026-12-03, [qa record](../../qa/2026-12-03-hub-vision.md)): a vision of the hub that shows the
lead's view of project management. Its format is the owner's Infospace «G0 vision board». It is built from three inputs:

1. industry standards;
2. the project's specifics;
3. the owner's way of working.

This research covers input 1 only.

- **Input 2:** the lead takes it from the repository.
- **Input 3:** the lead measures it from the session transcripts and the owner's artifacts.
- **The vision itself:** the lead writes it, because the owner asked for the lead's own view. So there is no synthesis
  agent.

## The question

What do the standards of project and portfolio management, of the ML life cycle, and of delivery and team measurement
recommend that a project's management hub show and keep? Two conditions shape the answer:

- **Who works on it:** one owner who decides, and a team of AI agents in fixed roles (lead, implementer, QA,
  experimenter, tracker).
- **What it is:** an R&D machine-learning project, run in sessions, with nights of autonomous work. The owner runs
  several projects with the same hub pattern (neural_trade, Hyperspace, landair).

For each standard element the research gives:

- what the standard asks for;
- the smallest artifact that would serve this project;
- what would be overkill here.

## Acceptance criteria (fixed before the run)

1. **Sources.** Every standard element cites its primary or official source, opened in this run. Anything not opened is
   labelled so.
2. **Coverage.**
   - Project management: PMBOK 7 (principles, performance domains, tailoring), PRINCE2 (principles, practices,
     management products), ISO 21502, and portfolio management (ISO 21504 or PMI's portfolio standard).
   - Agile: Scrum, Kanban, Evidence-Based Management, OKR, outcome roadmaps, Stage-Gate.
   - The ML life cycle: CRISP-ML(Q), MLOps maturity, the ML Test Score.
   - Training control and model registries: MLflow, W&B, TensorBoard, DVC.
   - Model passports: model cards, data sheets.
   - Delivery and team measurement: DORA, SPACE, flow metrics, Team Topologies, RACI.
   - Collaboration and portability: GitHub Projects and Issues, ADR, project templates across a portfolio.
3. **Tailoring.** Each element has a one-line tailoring note for this project, and says what is overkill.
4. **Verification.** A verify stage opens the sources of the key claims and tries to refute them; refuted claims are
   dropped and listed.
5. **Read-only.**

## Budget

At most 4 agents: 3 gather, 1 verify at `xhigh`. The ceiling is about 1.2M tokens, which is about 300k per agent as
measured on 2026-12-03. That is within the owner's approval of the «full research». No GPU.
