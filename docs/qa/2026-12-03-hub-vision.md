# The hub's redesign: a vision board of project management (owner, 2026-12-03)

After the hub critique (page 9, `docs/research/2026-12-03-hub-critique/`) the owner asked for a redesign of the hub.

## The owner's words (verbatim)

**First message.**

"Клод, спасибо за твою критику. Я обнаружил, что наша система хаба на мой взгляд была слишком привязана к моим
предпосылкам как непрофессионала, что чревато закостенелостью моего взгляда, его ограниченностью. В будушем это может
повредить модульности, стандартизации и коллаборации. Я хочу переделать хаб для улучшения управления проектом. Для этого
хочу попросить тебя потом mockup'ы всего хаба. У меня есть некоторые идеи от себя, но я не хочу, чтобы мы сделали какую-то
вещь, которая будет эпизодиально подходить к моим промптам, но не работать в системе. От тебя требуется сделать критику
моих решений, опираясь на здравый смысл, стандарты индустрии and be reasonably ambitious ... давай прокритикуем с точки
зрения стандартов индустрии мои предложения:

- построение хаба по лекалам стандартов управления проектами;
- построения пункта управления обучениями внутри хаба;
- в "стек" поместим визуализацию всех архитектур, которые мы пробовали с паспортом.

Также прокритиуй всю структуру хаба."

**Answer to the lead's question on depth:** "Полное исследование (Рекомендуется)". That option was the lead's: 7 agents,
about 1.5 to 2M tokens.

**Then:** "Давай сначала поговорим о сути моего запроса."

**After the lead's framing questions:** "Давай немного по-другому: семантика сейчас на мой взгляд углубит в контекст
анекдотичные случаи и уберет системность. Я хочу, чтобы ты создал видение хаба, который бы отображал твое видение
управления проектов. В каком формате: посмотри, каким образом создавались vision boards проекта infospace. Понимаю, что
это задача неопределенная. Вот исходные: Стандарты индустрии; Специфика проекта; Специфика моей работы с проектом."

## Lead's readings (the owner may correct each)

1. **The deliverable** is a vision board of the hub. It follows the format of the owner's Infospace «G0 vision board»: a
   gate report in the reader's order. Its chapters:
   - the decision;
   - the idea;
   - the screens, today beside the vision;
   - the journeys;
   - the plan with phases and gates;
   - the risks;
   - the owner's decisions with defaults.

   It has three levels of detail, and every number carries an honesty tag. The vision is the lead's own view of project
   management, built from industry standards, the project's specifics and the owner's way of working. The board's screens
   are the mockups the owner asked for.
2. **Research.** The approved «full research» budget is used for the standards input only, at about 1 to 1.2M tokens. The
   owner asked for the lead's vision, so the lead writes the vision, not a panel of agents.
3. **A standing rule for this owner.** When the owner proposes a design, the lead critiques it against common sense and
   industry standards and aims reasonably high. The lead does not build what fits one prompt but not the system.
   Recorded in CLAUDE.md "Talking to the owner".
4. **Question H** (what to do with the hub after its critique) stays open until the vision board's gate decision
   replaces it.

## Follow-ups (2026-12-03, later the same day)

**On the board's "work" chapter (verbatim):** «Также, что очень важно: в vision board указан раздел "work", который
описывает ПРОЦЕСС РАБОТЫ юзера конкретной роли с приложением, вокруг чего строится UI/UX.»

Lead's reading: the board's chapter 3 ("Работа") shows the roles and their relays. Each concept screen is a station of a
relay, and the interface is built around them.

**On round 5 of the board and the concept (verbatim):** «Моя критика: Очень мало визуализаций и графики. Перегруз
текстом.»

The measurement agreed with the critique:

- the round-5 concept had 3,029 visible words on 10 screens and one picture (the context map of the newcomer screen);
- the board had about 2,960 visible words and three charts.

An earlier lead statement of "about 8,300 words, 4,900 in chapter 2" was wrong: it counted a folded table.

The owner's approved format, page 5, carries 4 to 13 charts on each analytical tab, with a visual share of 0.23 to 0.55.

Lead's readings (the owner may correct each):

1. The critique answers question I with option (b): first change what the owner names. Question I stays open for the
   reworked board.
2. "Graphics first" is made checkable for every owner page, not only this one: `docs/presentation/text_budget.py`
   (D-078).
   - Its budgets were fixed before round 6 was drawn:
     - a concept screen: at most 150 visible words, at least 2 charts, a visual share of at least 0.35;
     - a board chapter: at most 250 words, at least 1 chart, a visual share of at least 0.30.
   - The build fails on a breach, or on more than 8 words in one chart label.
3. Descriptions move into tips that open on hover, keyboard focus and tap. A phone has no hover. Values stay labelled on
   the charts.
4. The reviewer's rubric had no criterion for text load. That is why round 5 graded 3.79 on screens the owner finds
   overloaded. Round 6 is checked by the text budget instead of another reviewer round (the stop rule stands).

Result, round 6, measured by `text_budget.py`:

- the concept has 579 words on 10 screens (44 to 75 a screen) and 31 charts, with a visual share of 0.37 to 0.46;
- the board has 726 words (32 to 139 a chapter), with a visual share of 0.35 to 0.67;
- the round-5 concept, rebuilt from commit 7f69de6e, fails the same check on every screen.

## The G0 answer (2026-12-03, evening)

**The owner (verbatim):** «Запускай. также сделай возможность замены людей на ролях на агентов. Работай автономно до
выполнения»

Lead's readings (the owner may correct each):

1. **G0 is approved.** «Запускай» is option (a) of question I. As chapter 1 of the board says, one «да» covers phases P0
   (the data foundation) and P1 (the desk and the relays). Gate G1 is the owner seeing the desk on real data. The next
   gate where the owner decides is G2.
2. **The board's decisions 2-8 take their defaults.** The board said «где ответа нет, действует умолчание»:
   - 2: the board comes as files;
   - 3: tasks and decisions stay in repository files;
   - 4: notebook 10 is the live console;
   - 5: the Sheet stays as it is;
   - 6: goal badges show «не измерено»;
   - 7: only neural_trade;
   - 8: question H stays open.
3. **Roles, not people (the critique the project rule asks for).** Assigning roles rather than people is the industry
   norm (RACI, Team Topologies), and it serves the owner's goals of modularity and collaboration. But accountability
   cannot move to an agent. Human oversight of consequential decisions is the standard for AI agents (NIST AI RMF;
   EU AI Act, article 14), and this project's own rule is «агент предлагает, человек подтверждает, проверка решает».
   The design therefore:
   - every role names its holder kind (a person or an agent) in one registry. The hub, the agent files and the operating
     model read it, and the build fails on drift;
   - a role held by a person can be taken by an agent:
     - the newcomer role by a fresh-context **newcomer agent**, which walks the onboarding path as a test of the hub;
     - the owner's role by an **owner's delegate**, which works within the owner's tolerances (PRINCE2 "management by
       exception"). It never authors the questions it answers, every decision is logged and reversible, and the owner's
       desk shows it;
   - the delegate never decides:
     - GPU time over a limit, publishing outside the repository, deleting runs or data, `master`, history, or the `nt`
       environment;
     - a cost or a choice that a recorded owner decision reserves (D-018 speed, D-024 budgets, D-029 deletion), or the
       direction (VISION);
     - its own scope;
   - the delegation level is the owner's question J. Until it is answered, the delegate is off.
4. **«Работай автономно до выполнения»** is D-017's mode for this work: P0 and P1 to gate G2, then the backlog in the order
   of STATUS "Next".
