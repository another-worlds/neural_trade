# funnel_night_v1: SPEC (fixed 2026-12-01 ~21:30, before any GPU time)

The first night under the funnel (D-072; OPERATING_MODEL "The funnel for exploratory work"). The owner granted the
GPU until 2026-12-02 07:00. The question: do the hygiene fixes of the architecture-paths page, level 1, pass a short
1-seed screen? If they do, does the best of them survive a 3-seed confirmation on folds nobody has scored?

## Data and layout (both stages)

- **Data:** Binance BTC/USDT 1-minute, `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (D-069 (2), D-071 (4)).
- **Layout:** the timed layout of `configs/scenarios/acc_recheck_binance.yaml`: TRAIN 43,200, VAL 30,000, CAL 30,000 and
  TEST 14,851 minutes; BATCH_SIZE 1024; EPOCHS 14; SHUFFLE_BUFFER 0; N_FOLDS 10.
- **Never-scored folds.** acc_recheck_v1 scored 10 OOS blocks, with fold starts 44,553 minutes apart. Shifting every
  fold start by 14,851 minutes (set A) or 29,702 minutes (set B) gives OOS blocks that fit, without overlap, between
  the scored ones. Each set's 10th entry is the original test-fold start; it is never run.
  - **Set A** (screen): 2025-10-27T16:46, 2025-11-27T15:19, 2025-12-28T13:52, 2026-01-28T12:25, 2026-02-28T10:58,
    2026-03-31T09:31, 2026-05-01T08:04, 2026-06-01T06:37, 2026-07-02T05:10, [2026-07-22T20:12]; folds -10..-2.
  - **Set B** (confirmation): 2025-11-07T00:17, 2025-12-07T22:50, 2026-01-07T21:23, 2026-02-07T19:56, 2026-03-10T18:29,
    2026-04-10T17:02, 2026-05-11T15:35, 2026-06-11T14:08, 2026-07-12T12:41, [2026-07-22T20:12]; folds -10..-6.

## Stage 2: GPU screen (1 seed, set A, 9 folds)

- **Arms:**
  - `control`: the defaults;
  - `skipfix`: `DIRECTION_SKIP_INIT: logistic`, `DIRECTION_SKIP_STANDARDIZE: true`, `DIRECTION_DEEP_ZERO_INIT: true`
    (NT-307; NT-322 finding 1);
  - `hygiene`: `skipfix` + `VARIANCE_CONTEXT: true` + `TRUNK_INPUT_NORM: standardize` + `LAMBDA_EXTENDED_TREND: 0`
    (NT-306, NT-305, NT-311).
- **Seed:** 0.
- **Metrics per cell, from the scorer and from CPU rescoring of `predictions_oos.npz`:**
  - **Direction:** the mean over h0-h2 of direction AUC (5 bps mask).
  - **Size:** the h1 Spearman of the predicted sigma with |move|, as acc_recheck_v1 part B.
  - **Guard-rail:** h1 CRPSS.
- **Pass rule:** paired differences arm minus control over the 9 folds, with 95% t-intervals.
  - Direction passes if its mean is at least +0.010 and its lower bound above 0.
  - Size passes if its mean is at least +0.020 and its lower bound above 0.
  - The guard-rail fails if the upper bound of its CRPSS h1 difference is below -0.005.
  - An arm passes the stage if at least one primary passes and its guard-rail does not fail.
- **Finalist:** among the passing arms, the one with more passed primaries; a tie goes to the larger size effect,
  then the larger direction effect. If no arm passes, stage 3 does not run, and the REPORT records a negative screen.
- **Tries:** 2 arms × 2 primaries = 4 screened hypotheses (recorded).

## Stage 3: confirmation (3 seeds, set B, 5 folds)

- **Arms:** the finalist and `control`. Folds -10..-6 of set B. Seeds 0, 1, 2.
- **Hypotheses:** each primary that the finalist passed in stage 2. Minimum effects as in stage 2: direction +0.010,
  size +0.020.
- **Test:** paired over the folds on the per-fold seed mean (D-046, D-070). Use the engine's comparator (NT-032) where
  it covers the metric; otherwise a paired t over the 5 fold means. Holm over the confirmed hypotheses. The
  guard-rail is the same as in stage 2.
- **Verdict per hypothesis:** confirmed, refuted or inconclusive, under the NT-032 rule with these minimum effects.

## Budget and stop

- A cell takes about 7.2 minutes (acc_recheck_v1). Stage 2 is 27 cells, about 3.3 GPU-h. Stage 3 is 30 cells, about
  3.6 GPU-h. The total is about 6.9 GPU-h, covered by D-072.
- No new cell starts after 06:15. Everything stops by 07:00.
- One GPU job at a time; check nvidia-smi first; the owner's other project is never touched.

## Deliverables

`runs/experiments/funnel_night_v1/REPORT.md` holds the stage 2 table, the finalist, the stage 3 verdicts, the tries
and the GPU time. Light run files are committed by path; heavy files stay ignored. Nothing in this SPEC changes after
the first GPU cell. Any deviation goes in the REPORT with its reason.
