# The session's organisation: owner answers of 2026-12-03

After the night of D-076 the owner asked to discuss the session's interim results on the project's organisation. The
session ran from 2026-11-27 to 2026-12-03.

## The request (verbatim)

"Добрый день, клод! Спасибо большое! У нас выходит отличный прогресс. Давай обсудим промежуточные итоги того, чего мы
достигли за эту сессию по части организации проекта."

## The lead's review (summary of the chat answer)

- **Built in the session:**
  - the report format, and the rule that numbers come from code and runs (D-074 point 4);
  - the funnel for exploratory work (D-072), whose first pass made the hygiene bundle the default (D-073);
  - the training contract, detectors and live panel (D-074; NT-325, NT-327 and NT-328 done);
  - the hub (D-075);
  - the night mode with parallel slots (D-076).
- **Numbers:**
  - 171 commits, three autonomous nights, 9 decision entries (two of them backfilled for earlier sessions);
  - 41 new backlog items, 16 done, 45 agent calls, all through the pinned roles;
  - QA failed 6 of 14 items on their first round (43%, against 26 of 95 before); all five settings and training-safety
    items (NT-323, NT-325 to NT-328) failed it, each on a real defect;
  - the night of D-076 cost about 3.0M implementer, 2.6M QA and 0.35M experimenter tokens (STATUS agent ledger).
- **Weak spots:**
  1. maths on a Sonnet implementer: NT-325 failed twice and passed after an Opus round, about 1.4M tokens for one item;
  2. the lead's errors: two settings quoted from memory on page 6; suites run beside the NT-336 timing spoiled about 40%
     of its runs;
  3. two red CI runs found only after the push;
  4. bookkeeping: 9 items in-progress since early October, 10 of 15 owner questions older than three weeks;
  5. model quality did not rise in the session.
- **Proposals:**
  1. maths items straight to an Opus implementer, as a pilot on three items with criteria fixed in advance;
  2. return the 9 stale items to todo, blocked or dropped with reasons, and split the questions into 5 live and 10
     parked;
  3. after NT-326 and NT-329, turn the implementer slot to predictive power (needs question D);
  4. the owner's view of the hub.

## The owner's answers (verbatim)

"Я думаю, что можно принять несколько решений.

* Математика - Опус макс
* Соннет можем позволить себе только как вотчер прогонов и малых ошибок.
* Да, давай переведем учетные задачи в todo вне плана, чтобы сейчас заняться другим.
* Вопросы давай сделаем отдельной вкладкой хаба
* Хаб - обсудим после"

In English:
- "I think we can make several decisions."
- "Maths: Opus max."
- "Sonnet we can afford only as a watcher of runs and small errors."
- "Yes, let's move the bookkeeping items to todo outside the plan, so that we can work on other things now."
- "Let's make the questions a separate tab of the hub."
- "The hub: we discuss it later."

## Lead's readings (the owner may correct each)

They are recorded in DECISIONS D-077:

- what counts as a maths item;
- QA of maths items stays on qa-deep (Opus high);
- other roles move to Opus 5.5 medium;
- the tracker stays on Haiku, with Sonnet allowed for its small fixes;
- the nine items are marked `off-plan`;
- the questions tab is checked against STATUS.

Proposal 3 got no answer, so STATUS "Next" is unchanged.
