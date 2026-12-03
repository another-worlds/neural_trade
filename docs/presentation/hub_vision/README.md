# The hub's G0 vision board (2026-12-03)

This folder builds the vision board of the hub's redesign. The owner asked for it on 2026-12-03
([qa record](../../qa/2026-12-03-hub-vision.md)), in the format of their Infospace vision boards: a gate report in the
reader's order. It has eight chapters:

1. the decision;
2. the idea;
3. the work: roles and relays;
4. the screens: today beside the concept;
5. the journeys;
6. the plan with phases and gates;
7. the risks;
8. the owner's decisions.

## Where the outputs live

The board and its concept screens show the owner's personal aggregates: their work rhythm and their other projects. The
repository is public, so the outputs and those aggregates never enter git. They live in the local folder
`D:/Разобрать/nt/nt_qa/hub_vision/`:

| path | what |
|---|---|
| `data/` | `project.json` from `data_gen.py`; the local `owner_work.json`, `portfolio.json` and `standards.json` |
| `img/` | the concept shots, today's hub and the phone views |
| `review_round*.json` | the independent reviewer's grades |
| `concept.html` | the interactive concept of the new hub |
| `hub_vision_board.html` | the board, one self-contained file |

## Build

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python
OUT=D:/Разобрать/nt/nt_qa/hub_vision
PW=D:/Разобрать/nt/desk_venv/Scripts/python.exe                 # Playwright and the installed Chrome
$PY docs/presentation/hub_vision/data_gen.py $OUT/data          # project facts from repository files
$PY docs/presentation/hub_vision/build_concept.py $OUT          # the concept screens
$PW docs/presentation/hub_vision/shots.py $OUT                  # pictures; fails on overflow, counts or the text budget
$PY docs/presentation/hub_vision/build_board.py $OUT            # the board
$PW docs/presentation/text_budget.py board $OUT/hub_vision_board.html   # the board's text budget (D-078)
```

## Files

| file | role |
|---|---|
| `data_gen.py` | The project's facts from repository files. It builds one model of the items in flight: who holds the ball, on which step, and which owner question each item waits for. |
| `concept.html` | The concept template: a shell for every role and ten screens, each a station of a relay. Every fact links to its source at the build commit. |
| `build_concept.py`, `shots.py` | Build the concept, then shoot every screen and state at 1440 px, two screens at phone width, and today's hub tabs. |
| `board_content.py` | The lead's curated Russian text: the thesis, the principles, what is taken from the standards, the roles and relays, the screens, the journeys, the plan, the risks and the decisions. |
| `board.html`, `board.js`, `build_board.py` | The board template, its chapters' script and its builder. Numbers come from the data at build time (D-074); the plan's dates come from a pace switch. |
| `../../hub/viz.js` | The chart kit, moved to `docs/hub/viz.js` by NT-350; the hub, the concept and the board read it: bars, waffles, forest plots, bullets, strips, timelines, a likelihood × impact grid, relays as chevrons, graphs, dot matrices, 100% bars, scatters. A chart lays out at its container's width; a tip opens on hover, focus and tap. |
| `../text_budget.py` | The owner's graphics-first rule as a check (D-078): visible words, charts and the visual share of every screen and chapter, with budgets fixed in advance. |

## Inputs and grades

**The standards input** is [docs/research/2026-12-03-hub-vision/](../../research/2026-12-03-hub-vision/README.md).

**The grades:**

- The rubric is fixed before grading: ten criteria, 0 to 5, with a target of 4.0. It is in `RUBRIC.md` of the local folder
  and is quoted on the board.
- A fresh-context QA agent grades each round from the pictures. It sees neither the lead's notes nor the earlier rounds.
- Every screen is shot at 1440 px and at 390 px. A horizontal overflow at 390 px fails `shots.py`, and so does a count
  that differs between two screens of one state.
- Every round's grades are kept (`review_round*.json` in the local folder), and the board shows them on its history
  line. Reviewers differ: round 4 graded lower than round 3 after round 3's fixes, partly because it found new errors.
- **Stop rule** (2026-12-03, written before round 5): round 5 is the last round before the owner sees the board.
  Screens below 4.0 stay as G0 debt, and their fixes are the first work of phase P0.

**Round 6 (graphics first, D-078).** The owner's critique of round 5 was «Очень мало визуализаций и графики. Перегруз
текстом». The rubric above has no criterion for text load, so round 6 is not graded by a reviewer.
`text_budget.py` checks it instead, with budgets fixed before the rework:

- the concept: 3,029 → 579 words and 1 → 31 charts;
- the board: about 2,960 → 726 words;
- every screen and chapter is within its budget.

`data/visual_round5.json` holds the round-5 concept (rebuilt from commit 7f69de6e) measured the same way. The board
draws it beside `data/visual_now.json`, which `shots.py` writes.
