# The project hub

The owner's documentation control center (owner request 2026-12-02, D-075): one advanced HTML page plus three shared
documents, each in the format that suits it. The texts are in simplified technical Russian (УТР) for a CTO and a
non-technical CEO alike.

| what | format | kept by | link |
|---|---|---|---|
| **Пункт управления neural_trade** (the hub) | HTML Artifact built from this folder | the lead; rebuilt every session | https://claude.ai/artifact/3dCtHYn7JJb8Cm1xAfiUWo |
| **План и история** | Sheets Artifact: tables Функции, Версии, Впереди | the owner and the lead together | https://claude.ai/artifact/DMbU5CBJxdakGgPfNPDr7G |
| **Стек** | Docs Artifact: architecture, its diagram, the builds and networks compared | the lead only | https://claude.ai/artifact/2KhVZ6SM6Qq8kPP2an7eqw |
| **Холст** | Whiteboard Artifact: Баги визуала, Макеты, Черновики, Принятое | the owner and the lead together | https://claude.ai/artifact/J52p7zRBKJ1nnvbBb9V1Mk |

The Sheet is written with the Claude Docs connector: node `1de59a43-4f26`, container
`640dc7bc-57c1-477a-a71c-b258122d1a2f`, engine `workbook` (the connector's `topic.sheets` guide). The Stack doc is
written with the same connector (`read` its link first). The board is written with the ArtifactData tool, by the
rules its type gives on `Artifact read` of its link (read before changing, pin every write to the version read).

## The owner's content rules (2026-12-02)

- **Show:** how versions and features evolved, what is done, the architecture and the builds and network types tried,
  the upcoming large tasks, and enough for a newcomer to find their way fast.
- **Do not show:** implementation details and specs; numbers in descriptions unless crucial (the stack part may show
  numbers); obsolete, forgotten or abandoned tasks; overloaded descriptions.
- **Style:** the simplest one for the separate documents, the most advanced one for the HTML page.
- **Updates:** after every session, automatically. The owner allows republishing to the same links without asking.

## Files

| file | role |
|---|---|
| `content.py` | the curated content: versions, sections with their goals and features, upcoming tasks, architecture, networks and builds tried, onboarding, glossary, and `QUESTIONS`, the owner's open questions for the «Вопросы» tab (D-077) |
| `build.py` | builds `out/hub.html` and `out/plan_rows.json`; links the three documents (`LINKS`) |
| `template.html` | the page; its style is page 5's (`docs/presentation/strategy_vision/template.html`), read at build time |
| `scripts/backlog_items.py` | reads BACKLOG and ROADMAP into `data/backlog_items.json`; a feature's status follows its backlog items |
| `scripts/sheet_sync.py` | keeps the Sheet and the build in step without overwriting the owner's edits |
| `scripts/canvas_snapshot.py` | summarises the board into `data/canvas.json`, which the hub's «Холст» tab shows |
| `data/sheet_pushed.json` | what the last push left in the Sheet, with its revision |
| `model.py` | the hub's data model (NT-349): builds `data/model.json` from repository files only and validates it against `schema/` |
| `schema/*.schema.json` | one JSON Schema (draft 2020-12, closed) per record kind of the model |
| `roles.json` | the role holders (D-079): each role's holder kind and holder, who may stand in, its stations and hand-offs |
| `delegation.json` | the owner's delegation (D-079): the level (`off` until question J), the levels, `deadline_days`, the never-list with each entry's rule |
| `data/delegate_log.json` | the owner's delegate's decision records, appended by the lead; empty until the delegate acts |
| `data/model.json` | the generated model, committed (light, repository facts only) |

**The data model** (`model.py`, NT-349) is the one source every hub module reads (D-074: numbers come from files).

- **Parts:** the owner questions, decisions, MVP milestones, items in flight, RAID entries, roles, the delegation,
  tolerances, network passports, CI runs, runs per week, agent calls, the backlog counts, STATUS's agent ledger,
  OPERATING_MODEL's models table and single facts, plus `meta` (the build commit, the date, the source files of each
  part). Each part has its schema in `schema/`.
- **Sources:** STATUS, BACKLOG (through `scripts/backlog_items.py`), DECISIONS, ROADMAP, OPERATING_MODEL,
  `configs/default.yaml`, the research skill, the frontmatter of `.claude/agents/*.md`, `content.py`, `roles.json`,
  `delegation.json` and `git ls-files runs`. `.claude/agent_ledger.jsonl` is local and gitignored. When it is absent (CI,
  a worktree), `agent_calls.source` is `absent`. Only entries with a session id count; an entry without one comes from
  running the hook by hand.
- **Derived values, with their rules in `model.py`:**
  - a question's `default` and `reversible`: only from `content.py` (the lead's judgement). A question without them
    fails the build;
  - a question's `delegable` and `never_hits`: `delegable` is false when its STATUS lines touch a never-list entry
    (`NEVER_MATCH`). The owner's delegate never takes such a question, reversible or not;
  - the RAID entries: from STATUS, with likelihood and impact on a 1-3 scale by fixed rules. Each has a stable id:
    `issue:<NT id>` (a known defect or a blocked item), `issue:defect-<first words>` (a defect without an item),
    `assumption:data`, `risk:model-quality`, `dependency:question-<id>`;
  - the tolerances: each limit is matched in its source sentence, which the model quotes with its line;
  - an agent role's model and effort: from its file's frontmatter, and the lead's from the models table.
- **Commands:** `$PY docs/hub/model.py` writes and validates; `docs/hub/build.py` runs it first and fails on any schema
  error. `tests/test_hub_model.py` runs in the fast suite. The concept builder of the hub vision board
  (`docs/presentation/hub_vision/data_gen.py`) reads the same model.

**The build fails** when a feature names a backlog item that does not exist, when a plan text holds a digit (owner: no
numbers in descriptions), or when a number on the stack part is not found in the file its `src` names, to the digits
written (D-074: numbers come from files). Matching anywhere in the cited file is a guard against typos and memory, not
a proof that the number is the right one; the lead still quotes from the report's verdict line.

**The «Вопросы» tab** (owner, D-077) shows the questions waiting for the owner, live and parked, with their options and
the lead's recommendation. STATUS "Waiting for the owner" is their source. The build fails when `QUESTIONS` and STATUS
list different ids, put a question in a different group (live or parked) or give another date asked, and when a number in
a question is not in that question's own lines in STATUS. The owner answers in the chat.

## At the end of every session (the `/handoff` skill)

Set `PY=C:/Users/Step/miniforge3/envs/nt/python`, `PYTHONIOENCODING=utf-8`, and work from the checkout.

1. **Board.** ArtifactData `list` of `elements` (`query.limit` 1000, `out_dir` in the scratchpad), then
   `$PY docs/hub/scripts/canvas_snapshot.py <out_dir>/elements`. New owner items: a visual bug becomes a fix or a
   backlog item; when the lead changes the board, it follows the board type's rules (read, pin versions, move a fixed
   bug's card to «Принятое» with its item id).
2. **Sheet.** `readSheets`. If its revision equals the one in `data/sheet_pushed.json`, nobody edited it. Otherwise read
   the three tables (`readCells`), save their `rows` to one JSON file and run `sheet_sync.py check <file>`; bring every
   owner edit it lists into `content.py` or the backlog first.
3. **Content.** Update `content.py` for what the session changed: new features and versions, networks or builds tried,
   the upcoming list, and `QUESTIONS` when STATUS "Waiting for the owner" changed (a question asked, answered or
   parked). Statuses need no edit: they follow the backlog.
4. **Build and publish.** `$PY docs/hub/build.py` (it also rewrites and validates `data/model.json`). If the page's layout changed, look at it once in a headless browser.
   Publish `docs/hub/out/hub.html` with the Artifact tool. In the session that published it, the same `file_path`
   keeps the link. In a new session, first `Artifact read` the hub's link, then publish with `url` set to it.
5. **Sheet push.** `$PY docs/hub/scripts/sheet_sync.py payload` (or the payload `check` wrote), send it with `update`
   (`base` = the revision read), then `sheet_sync.py mark-pushed <the revision the update returned>`.
6. **Stack doc.** When the architecture or a comparison changed, update the doc's section (Docs connector).
7. **Commit** `docs/hub/` with the handoff (content, scripts, data, out).
