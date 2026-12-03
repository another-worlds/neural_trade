# Hub critique and the practice of comparable systems: scope (written before any agent runs)

Owner, 2026-12-03 (verbatim): "Теперь задача: прокритикуй хаб с точки зрения. глубоко исследуй инструментарий и практики
подобных систем." Run as a `/research` workflow (D-061).

## The question

Critique the project hub, then research the tools and practices of comparable systems in depth. The hub (D-075) is one HTML
control page and three shared documents:

- the page, `docs/hub/` (template, build, content, the built `out/hub.html`);
- the Sheet «План и история»;
- the Doc «Стек»;
- the Whiteboard «Холст».

Comparable systems:

- internal developer portals and documentation hubs;
- docs-as-code and documentation frameworks;
- decision records;
- roadmap and status communication for executives;
- ML-project dashboards and experiment tracking;
- documentation maintained by AI agents.

**Viewpoints** (lead's reading: the owner's sentence breaks off after "с точки зрения"; these are the audiences of the brief,
D-075):

1. a non-technical CEO;
2. a CTO;
3. a newcomer;
4. the owner as the one who decides (the «Вопросы» tab, D-077);
5. the agent that keeps the hub current at every session end.

## The decision it feeds

The owner's hub discussion, deferred by D-077 ("Хаб - обсудим после"): what the hub should keep, change, add or drop. The
research changes nothing in the hub; the owner decides on its recommendations.

## Inputs

| What | Where |
|---|---|
| Brief and rules | DECISIONS D-074 (point 4), D-075, D-077; `docs/hub/README.md` |
| Page sources | `docs/hub/template.html`, `build.py`, `content.py`, `scripts/` |
| The built page | `docs/hub/out/hub.html` (v6, 2311b06c) |
| Screenshots of all six tabs | desktop 1400 px and phone 390 px, `D:/Разобрать/nt/nt_qa/hub_critique/shots/` |
| The Sheet's rows | `docs/hub/out/plan_rows.json`, `docs/hub/data/sheet_pushed.json` |
| The board | snapshot `docs/hub/data/canvas.json` |
| The Doc | text snapshot `D:/Разобрать/nt/nt_qa/hub_critique/stack_doc.md` |
| The project docs the hub summarises | `docs/STATUS.md`, `docs/BACKLOG.md`, `docs/ROADMAP.md`, `docs/DECISIONS.md` |
| The owner's report pages | `presentations/5_strategy_vision.html` to `8_training_control.html` |

## Acceptance criteria (fixed before the run)

1. **Evidence.** Every strength or weakness of the hub cites evidence: a file and line, a screenshot, or a section of a
   shared document. Every claim about an external tool or practice cites a URL, preferring official documentation or the
   primary source.
2. **Coverage.**
   - Each of the five viewpoints gets at least three findings.
   - Each of the six research areas gets at least two named tools or practices.
   - For each one, the finding says what it does that the hub does not, or does better or worse.
3. **Recommendations.**
   - They are ranked by impact and effort, with effort stated as S, M or L.
   - Each one states its risks and the viewpoint it serves.
   - Each one is checked against the recorded decisions: D-013, D-014, D-028, D-074 point 4, D-075's content rules and
     its permission to republish, and D-077.
   - A recommendation that would change an owner decision is labelled "needs the owner".
4. **Verification.** A verify stage tries to refute:
   - the tool facts, by opening the source;
   - the hub facts, by opening the file;
   - the ranking.

   A refuted claim is dropped or corrected, and the report lists it.
5. **Open points.** The synthesis lists what is still unverified.
6. **Read-only.** The research edits nothing in the hub or the shared documents.

## Budget

At most 8 agents:

- 4 gather;
- 2 independent analyses;
- 1 verify, at `xhigh`;
- 1 synthesis.

The ceiling is about 1M tokens (estimate: 0.7 to 1.0M). No GPU.

## Output

- This folder: README.md (the synthesis) and the workflow's findings.
- The owner gets a page in the report format (CLAUDE.md "Reports for the owner").
