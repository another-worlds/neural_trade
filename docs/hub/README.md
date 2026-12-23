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
| `content.py` | the curated content: versions, sections with their goals and features, upcoming tasks, architecture, networks and builds tried, onboarding, the glossary, `QUESTIONS` (the owner's open questions, D-077; a question may list its reserved rules in `never`), and the page's Russian titles: `RAID_TITLES` (one per RAID id of the model), `ITEM_TITLES`, `MILESTONE_TITLES`, `DECISION_TITLES` |
| `build.py` | builds `out/hub.html` from the model and `out/plan_rows.json` for the Sheet; links the three documents (`LINKS`) |
| `template.html` | the page (NT-350): the shell of the approved concept (a rail of modules, a top bar, a phone strip, the tip) and its modules; style and helpers from page 5 (`docs/presentation/strategy_vision/template.html`), read at build time |
| `viz.js` | the chart kit, shared with the hub vision's concept and board (`docs/presentation/hub_vision/`) |
| `check_page.py` | the page check (run with the desk_venv Python): the text budget per module, one value per count key, no overflow at 390 px, no console error, the shared documents linked, «since the last visit», and the language guard: no run of three or more Latin words, where hyphenated and slashed words count as words and a token with a digit, a dot or an underscore (code, paths, ids) breaks a run (NT-353; `tests/test_hub_page.py`) |
| `scripts/backlog_items.py` | reads BACKLOG and ROADMAP into `data/backlog_items.json`; a feature's status follows its backlog items (`build.py` `status_of()`: all done → готово; any blocked → стоит; any done or in progress → в работе; else в планах) |
| `scripts/sheet_sync.py` | keeps the Sheet and the build in step without overwriting the owner's edits |
| `scripts/canvas_snapshot.py` | summarises the board into `data/canvas.json`; the page shows its date and newest notes in the tip of the «Холст» link |
| `data/sheet_pushed.json` | what the last push left in the Sheet, with its revision |
| `cards.py` | the experiment cards (NT-389): reads every `runs/experiments/<study>/card.json`, reads each number from the study's results file by its key path and checks it (below); `model.py` keeps the result as the model's `experiments` part |
| `schema/card.schema.json` | the schema of a card file (key paths only, no numbers); `schema/experiment.schema.json` is the card as the model keeps it |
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
    (`NEVER_MATCH`, case-insensitive), or when `content.py` lists a reserved rule for it (`never`: a never-list id, or an
    owner decision such as D-050, which counts as `reserved_cost`; NT-350). The hits are the union of both. The owner's
    delegate never takes such a question, reversible or not;
  - the RAID entries: from STATUS, with likelihood and impact on a 1-3 scale by fixed rules. Each has a stable id:
    `issue:<NT id>` (a known defect or a blocked item), `issue:defect-<first words>` (a defect without an item),
    `assumption:data`, `risk:model-quality`, `dependency:question-<id>`. STATUS "Known defects" is split into entries
    at every `;`, so never put a semicolon inside one defect (it becomes two entries and fails the build twice over,
    2026-12-05). The entry's first item id names it;
  - the agent ledger: the table `| item | implementer | QA rounds |`, in STATUS or in the file under `runs/` that
    STATUS's "Agent ledger" bullet names (NT-518). A cell gives tokens as `<n>k` and one PASS or FAIL per round of QA.
    The panel "С первого раза" counts this session's works from it and the earlier ones from D-077;
  - the tolerances: each limit is matched in its source sentence, which the model quotes with its line;
  - an agent role's model and effort: from its file's frontmatter, and the lead's from the models table.
- **Commands:** `$PY docs/hub/model.py` writes and validates; `docs/hub/build.py` runs it first and fails on any schema
  error. `tests/test_hub_model.py` runs in the fast suite. The concept builder of the hub vision board
  (`docs/presentation/hub_vision/data_gen.py`) reads the same model.

**The build fails** when a feature names a backlog item that does not exist, when a plan text holds a digit (owner: no
numbers in descriptions), or when a number on the stack part is not found in the file its `src` names, to the digits
written (D-074: numbers come from files). Matching anywhere in the cited file is a guard against typos and memory, not
a proof that the number is the right one; the lead still quotes from the report's verdict line.

**The page** (NT-350, phase P1 of the hub vision, D-079) reads `data/model.json` only, plus the curated Russian texts of
`content.py`; every number on it comes from the model or is computed from it in the page (D-074). Built modules: Стол
владельца, Задачи, Эксперименты (NT-389), Решения, Цели и вехи, Здоровье и ресурсы, Команда и правила, Новичку. Исследования and Модели (phase
P2) and Все проекты (phase P3) show in the rail, disabled. The three shared documents are linked in the rail and the top
bar. «С прошлого визита» counts from the viewer's last visit, kept in that browser only (`localStorage`
`nt_hub_last_visit`, the date only); a first visit counts from the newest commit whose message starts with "Handoff:".
Question ages count to the viewer's date. No personal data enters the page: the repository is public. The build fails
when a RAID entry of the model has no Russian title, and when RUNBOOK's fast-suite row or OPERATING_MODEL's first-task
rule (which the «Новичку» module quotes) can no longer be found.

**The experiment cards** (NT-389, D-084 reading 2) fill the module «Эксперименты» (`#s11`), newest first by `seq` (the
experiment's place in the D-084 loop). A card, `runs/experiments/<study>/card.json`, gives the Russian title and the reason
(no digits), the funnel stage, the verdict (`lead`, `win`, `stopped`, `reversed`), the figure, the REPORT, the headline
arm (the best decided arm, or the arm the REPORT names) and the benchmark (buy-and-hold), and for each cost (0 and 10 bps
per side) the key paths of net Sharpe and P&L per block as [point, low, high] in the results file. A key path is
dot-separated; a segment is a key, an index `[3]` or a selector `[arm=VT-net,band=0.1,cost_bps=0]`. **The build fails**
on a missing or ambiguous key path, a value that is not a finite number, an interval that does not hold its point, a
path that does not show its line's cost (`cost_bps` or a `_c<cost>` key) or does not name its own arm, a number that,
rounded as the page shows it, is not in the study's REPORT, and a digit in a card's Russian text. The figures are
embedded once each, as WebP at most 1620 px wide (`build.py` `FIG_*`; the build fails past `FIG_BUDGET` bytes in all);
the thumbnail opens the full-size figure in the page, which links the original PNG at the build commit. To add a card:
write the study's `card.json` after its REPORT is committed, then build; `check_page.py` check 8 checks the module.

**The owner's questions** (owner, D-077) show on the desk and in «Решения», live and parked, with their options, the
lead's recommendation, the default, reversibility (↺ / ⚠) and delegability (◇ / ◆). STATUS "Waiting for the owner" is
their source. The build fails when `QUESTIONS` and STATUS
list different ids, put a question in a different group (live or parked) or give another date asked, and when a number in
a question is not in that question's own lines in STATUS. The owner answers in the chat. **An open item named in a live
question's STATUS lines counts as waiting for that answer** («ждёт владельца» in «Задачи»): name there every item that
waits, and no open item that does not.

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
4. **Build, check and publish.** `$PY docs/hub/build.py` (it rewrites and validates `data/model.json` first, then the
   page). Then `D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/hub/check_page.py docs/hub/out/hub.html --shots
   <scratch>/hub_shots`: every check must pass. If the page's layout changed, look at the shots of every module at 1440
   and 390 px. Publish `docs/hub/out/hub.html` with the Artifact tool. In the session that published it, the same `file_path`
   keeps the link. In a new session, first `Artifact read` the hub's link, then publish with `url` set to it.
5. **Sheet push.** `$PY docs/hub/scripts/sheet_sync.py payload` (or the payload `check` wrote), then `sheet_sync.py verify`
   right before sending: it refuses a payload made from another build than the present one (NT-347). Send it with `update`
   (`base` = the revision read), then `sheet_sync.py mark-pushed <the revision the update returned>`.
6. **Stack doc.** When the architecture or a comparison changed, update the doc's section (Docs connector).
7. **Commit** `docs/hub/` with the handoff (content, scripts, data, out).
