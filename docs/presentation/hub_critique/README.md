# Hub-critique page (2026-12-03)

`presentations/9_hub_critique.html`, in Russian, for the owner. It answers the owner's request of 2026-12-03: "прокритикуй
хаб ... глубоко исследуй инструментарий и практики подобных систем". The research behind it is
[docs/research/2026-12-03-hub-critique/](../../research/2026-12-03-hub-critique/README.md).

The page has these parts:

- the verdict;
- four tiles, recomputed at build time from the project's files;
- 9.1, what each of five readers finds in the hub;
- 9.2, the weaknesses;
- 9.3, the strengths;
- 9.4, the practice of comparable systems, by area, with sources;
- 9.5, the recommendations on an impact × effort map, then each in turn;
- 9.6, the verification, the criteria, and the research's cost;
- question H.

## Rebuild

```bash
C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_critique/build.py
```

## Where the content comes from

| What | Where |
|---|---|
| The findings | `wf_synth.json`, `wf_audit.json`, `wf_verify.json` and `wf_meta.json` in the research folder |
| The Russian text | `ru.py`, the lead's translation of the findings |
| The tiles | the hub's own status rules (`docs/hub/build.py`), `docs/hub/data/backlog_items.json`, `docs/hub/out/hub.html` and `docs/ROADMAP.md` |
| Question H | `docs/hub/content.py` `QUESTIONS`, the same entry the hub's «Вопросы» tab shows |

**The build fails** when:

- a finding has no translation;
- a number in a Russian text is not in its English source item. The translation may not add or change a number (D-074).
  The check caught one case while the page was being made.

The style and the chart helpers come from `../strategy_vision/template.html` at build time.
