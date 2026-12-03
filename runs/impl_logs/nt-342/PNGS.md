# NT-342 renders (looked at by the implementer)

Script: `runs/impl_logs/nt-342/render.py <out> <run_dir> <prefix>` (scripts/notebooks/render.py's headless Edge).

- `png/20261202T223511Z_*.png`: notebook 10's run 20261202T223511Z-0d2047cd-dirty-09778eb4 (main checkout runs/).
  - Saturation: amber collapse zones (p_up_collapsed is soft in v1); the gru_saturation label reads
    "share of |h| > bound: soft alarm above 0.9" with a backdrop, and the panel title says the monitor reads the share
    line only.
  - Gradients_and_LR: the "other terms" bar is #55544f hatched, distinct from coherence #8a8984 (CIE76 21.4).
- `png/funnel_hyg_noTIN_f-4_*.png`: runs/scenarios/funnel_night_v1_attrib/20261201T232214Z-006d0d20-f75e6d62-hyg_noTIN__f-4__s0-38921e,
  a stored run whose clipped shares cross 0.25 on the right (0.23, 0.26 main; 0.35, 0.40 indicator): the label
  "monitor: soft alarm above 0.25" sits at the left end, clear of both lines. This run has no monitor files, so its
  Alarms and P(up)/sigma views say "not logged" (unchanged behaviour).
- Before the fix (for comparison, not committed): D:/Разобрать/nt/nt_qa/nt342_before/.
