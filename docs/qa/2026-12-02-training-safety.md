# 2026-12-02: making errors in the training mathematics impossible or loud (owner Q&A)

Context: the lead had added pseudocode and code snippets to page 6, section 4.1. In its own check before sending, it
found two of its numbers wrong: it had written `INDICATOR_GRAD_MULT` as 20 (the original's value) instead of today's
5, and the horizons as 1/5/15 instead of 10/15/20. The decision this record settles is D-074.

## Round 1: the owner opens the topic

**Owner (verbatim):** "Спасибо! Вижу, что ты ошибся. Это нормально. Сейчас очень важно, чтобы мы подходили к
математике обучения серьезно. Давай попробуем создать условия, где ошибки будут минимальны. Я видео много постов, где
ошибки в сложныъ системах выдаюься за саботаж, но это неправда: нужна систематика, которая не даст выбрать
неправильный learning rate, игнорировать гиперпараметры и прочее. Что ты думаешь? Давай обсудим."

**The lead's proposal (summary):**

The project's errors are mostly silent: a wrong value runs without failing. The lead listed past errors and the
automatic check that would have caught each one:
- the original's ×20 forward multiplier;
- the zero-gradient trend term;
- the trend term in USD², and loss weights clamped at 1000;
- LAMBDA_VOL lifted from 0 to 0.1 (D-058);
- the untrained skip (NT-307);
- the night's verdict rule;
- the lead's own two numbers.

Gaps today:
- LR 1e-3 (Adam's default), the indicator ×5 and the clip of 20 have no recorded choice and no check.
- The config guard's failing-regions file is empty (NT-051 has been blocked since 2026-10-08).
- Every A/B so far shared one LR across its arms.
- WEIGHT_DECAY 0.004 does nothing under the default optimizer, adam.
- Per-term gradient shares have never been measured on real trainings (NT-098).

Proposal: a training contract.
- **Checks before training:**
  1. the effective config equals the requested one;
  2. every knob has an effect;
  3. each loss term's value at initialisation and its units;
  4. a gradient census;
  5. the LR by measurement;
  6. a one-batch overfit.
- **Rules:**
  - a maths spec before any code change to losses, gradients or training;
  - verdicts by the comparator only;
  - numbers in reports from files only.

Three questions, with the lead's recommendations:
1. Tune the LR per arm in A/B: yes.
2. The contract blocks on checks 1-4 and 6, and warns on 5 until its thresholds are calibrated.
3. Write the spec now, with NT-323 in parallel.

## Round 2: the owner agrees and adds the live panel

**Owner (verbatim):** "Слушай, это звучит превосходно, спасибо! Как я тебя понял: не все можно проверить архитектурно
и не стоит пытаться. Если мы установим харнесс и/или систему автоматических проверок во время обучения, то сможем
сделать его чувствительным к ошибкам.

ТЫ будешь смеяться, но на потерянной модели с моего другого умершего компа(где была дневная модель) была также система
realtime мониторинга. Я сам ее разработал: это продвинутая интерактивная панель управления обучением.

Частички ее были в наших jupyter  ноутбука.

С помощью этой панели я в прямом эфире видео статус обучения, аномалии и прочие проблемы. Однако, я не мог видеть все.

Что это давало: я даже без полных прогонов и долгих проверок мог практически сразу обнаруживать аномалии в обучении и
проверял их на ходу. Эффект был гигантским: итерации сокращались до минут.

Мне кажется, тут мы с тобой сошлись в итоге.

Что думаешь?"

**What survives of the owner's panel in the repo (the lead checked):**
- The notebook cell "TRAINING OR LOADING MODEL WITH INTERACTIVE VISUALIZATION" of commit 37e8d66f had a progress bar,
  Pause / Resume / Stop buttons, and live outputs for loss, metrics and batch metrics.
- The callback `make_interactive_plot_callback` of master 7002a716 `model.py` plotted:
  - batch loss and direction metrics every 10 batches;
  - epoch loss, validation loss, direction accuracy and F1.
- Today both live on as `src/neural_trade/visualization/plotly_training.py` (the `interactive_plot` callback) and
  notebook 01.
- Notebook 08 follows a long run: losses, LR, step time, ETA and validation CRPS.
- NT-037 logs per-step health that nothing watches live: gradient norms per group, clip counts, dead zones, and every
  loss term's contribution.
- Only non-finite values stop a run (StabilityGuard, NT-038).

**Decision:** D-074, and the items NT-325 to NT-329.

## Round 3: the owner proposes a controlling harness and an expert system

**Owner (verbatim):** "Супер.  Тогда у нас будет человеко-ориентированная контрольная панель обучения и экспертная
система оценки качества.

Давай к ней еще прикрутим харнесс, который будет контролировать обучение.

Мы выигрываем вдвойне: это могу видеть я, а ты также сможешь автономно управлять и оценивать обучение.

Давай тогда сделаем развернутой экспертную систему, ведь твои способности оценки инфморации кратно выше.

Я думаю, что ты харнесс должен быть крайне нетолерантен к аномалиям и активно модифицировать сети до качественного
обучения.

Что думаешь?"

**The lead's position (summary, pending the owner's answer):** yes, with one boundary.

- **Health:** the mechanics of training. The harness may repair it on its own, from a fixed playbook of remedies, with
  every action logged.
- **Quality:** what the network predicts. The harness never tunes toward it on data that verdicts use. It is judged
  only by the funnel, with tries counted and confirmation on untouched folds.

The harness has zero tolerance for hard anomalies: it stops, attributes and diagnoses. Thresholds for soft anomalies
are calibrated on stored runs.

Every error found joins a failure catalog as a rule plus a regression test.

Question asked: which actions may the autopilot take on its own?
- (a) stop and diagnose only;
- (b) also roll back to the last good checkpoint and lower the LR (recommended);
- (c) also change the architecture or the hyperparameters. Only in the exploratory stages, and at run level, through
  the lead.
