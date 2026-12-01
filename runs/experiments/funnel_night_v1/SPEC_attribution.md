# funnel_night_v1, attribution screen: SPEC (fixed 2026-12-02 ~03:00, before its first GPU cell)

This is an exploratory GPU screen, the stage-2 kind, run after the confirmation (REPORT.md). Stage 3 confirmed that
`hygiene` beats `control` on size, and its CRPSS guard-rail improved. Direction was inconclusive under the NT-032
rule.

**Question:** which of the bundle's three non-skip components does the bundle need?
- `skipfix` alone was screened in stage 2: direction +0.016, size −0.006.
- So the size gain comes from the other three components: `VARIANCE_CONTEXT`, `TRUNK_INPUT_NORM` and
  `LAMBDA_EXTENDED_TREND: 0`.

This screen gives no verdict and never feeds a default by itself.

## Design

**Arms** (leave one out of `hygiene`; the omitted key falls back to its default):
- `hyg_noVC`: `hygiene` without `VARIANCE_CONTEXT: true`;
- `hyg_noTIN`: `hygiene` without `TRUNK_INPUT_NORM: standardize`;
- `hyg_noLET`: `hygiene` without `LAMBDA_EXTENDED_TREND: 0`.

**Folds, code and data:**
- The stage-2 folds: set A, folds −10..−2, seed 0. The confirmation folds of set B are not touched again.
- The same pinned worktree (`D:/Разобрать/nt/nt_exp_funnel_night`, 006d0d20), data and layout as stage 2. Each new
  cell therefore pairs with stage 2's `hygiene` and `control` cells on the same fold.

**Metrics:** as stage 2 (direction: mean h0-h2 AUC; size: h1 Spearman of sigma with |move|; CRPSS h1).

## Reading rule (fixed now; exploratory labels, not verdicts)

- **Drop effect of component X** = `hygiene` − `hyg_noX` per fold, with a 95% t-interval over the 9 folds.
- **X is "needed for size"** if the size drop has a mean of at least +0.010 and a lower bound above 0.
- **X is "needed for direction"** if the direction drop has a mean of at least +0.005 and a lower bound above 0.
- **Otherwise:** "not shown needed". This is not evidence that X does nothing: one seed has low power.
- **Tries:** 3 components × 2 primaries = 6, exploratory and counted.
- **Choosing a smaller bundle from this screen** would be a choice made on set A. It would need its own
  confirmation on folds no stage has used.

## Budget and stop

- **Cost:** 27 cells. Stage-2 cells took about 5.3 minutes, so this is about 2.4-2.8 GPU-h, inside the owner's
  window (D-072).
- **Order:** fold-major, the three arms of a fold together, so a run cut short stays paired.
- **Stop:** no cell starts after 06:15. Before each launch, nvidia-smi must show the GPU free; the owner's other
  project is never touched.
