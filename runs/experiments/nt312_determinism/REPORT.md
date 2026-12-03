# NT-312 (1)-(2): run-to-run spread on the GPU, default mode against the deterministic mode

_Written by the lead from the experimenter's returned text (2026-12-04 night); the harness kept the experimenter from
writing this file. Evidence: the light files in this folder (branch `nt-312-exp` 93cbca5a), `summary.json`,
`driver_log.jsonl`, `analyse.py`._

This is a measurement only: acceptance points 1 and 2. Point 3, whether verdict studies run deterministic, is the
lead's (D-082). Point 4, the wider golden record, is an implementer's. It is not a pre-registered study, so it draws no
verdict.

## Setup

- **Cell:** `configs/scenarios/monitor_v2_noprobe.yaml`, arm `noprobe` (`PROBE_GRADIENTS: false`), fold -10, seed 0.
  - Today's default network: the hygiene bundle, D-073.
  - BTC/USDT 1-minute bars, a 60-minute window, horizons of 10, 15 and 20 minutes.
  - Data: `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (sha256 b2b28099...), on the timed layout: 30
    days of training, and 30,000 minutes each of validation and calibration.
  - Batch 1024, `EPOCHS: 14`, early stopping, loss-weight calibration on.
- **Specs:** `specs/nt312_default.yaml` and `specs/nt312_det.yaml`, the cell's spec reduced to one fold and seed, with
  `save_artifacts: true` so the served weights can be hashed. `nt312_det` also sets `DETERMINISTIC_GRU: true`.
- **Code:** the pinned worktree at `remediation/plan` 1211d6bd. The stores were written in the main checkout.
- **Order:** D, N, D, N, D, N, interleaved. Each run had a fresh `--store` (`store_<mode><k>/`). The GPU was free
  before each launch (fb 581-617 MB, sm 0%).

### What "deterministic mode" was

- **The setting:** `DETERMINISTIC_GRU: true` builds the Bi-GRU in `models/gru_attention.py` with `unroll=True`, so
  the cuDNN-fused kernel is not used. Nothing else changed.
- **`seed_everything(seed, deterministic=True)` is out of reach.** The engine cannot call it, because the trainer calls
  `seed_everything(SEED)` without the flag.
- **It would add nothing anyway.** `import neural_trade` sets `TF_DETERMINISTIC_OPS=1`, and in TF 2.10.0 that already
  makes `is_op_determinism_enabled()` return True (checked in the `nt` env). So every run, default included, has op
  determinism on, and D-025's note that the two are different modes does not hold for TF 2.10.
- **What op determinism does not cover** is the cuDNN GRU kernel (NT-074, NT-114).

## Results

"served ep" is the best-validation epoch. Early stopping stopped every run at epoch 8. "weights sha" is a sha256 over
the sorted datasets of the cell's `weights.h5` (the array bytes).

| run | mode | run id | served ep | best val_loss | ep0 train loss | ep0 val_loss | AUC h0 | AUC h1 | AUC h2 | CRPS h1 | s/step | weights sha |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | det | 20261203T204552Z-1211d6bd-596a9328-noprobe_det__f-10__s0-8d190f | 2 | 6.531252384185791 | 6.88884973526001 | 6.706891059875488 | 0.520989 | 0.528692 | 0.540397 | 76.3666 | 0.6228 | 0efb52a85ed0a88d |
| N1 | default | 20261203T205616Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da | 2 | 6.531994819641113 | 6.888574123382568 | 6.706021785736084 | 0.520874 | 0.528538 | 0.539591 | 76.5972 | 0.5201 | 14925eee095612f2 |
| D2 | det | 20261203T210618Z-1211d6bd-596a9328-noprobe_det__f-10__s0-8d190f | 2 | 6.531252384185791 | 6.88884973526001 | 6.706891059875488 | 0.520989 | 0.528692 | 0.540397 | 76.3666 | 0.6001 | 0efb52a85ed0a88d |
| N2 | default | 20261203T211640Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da | 2 | 6.529294490814209 | 6.888701438903809 | 6.705410480499268 | 0.521022 | 0.528719 | 0.539956 | 76.4646 | 0.4399 | 7d8c41257c5c36e3 |
| D3 | det | 20261203T212449Z-1211d6bd-596a9328-noprobe_det__f-10__s0-8d190f | 2 | 6.531252384185791 | 6.88884973526001 | 6.706891059875488 | 0.520989 | 0.528692 | 0.540397 | 76.3666 | 0.7185 | 0efb52a85ed0a88d |
| N3 | default | 20261203T213630Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da | 2 | 6.533414363861084 | 6.888528823852539 | 6.706324100494385 | 0.520948 | 0.528702 | 0.540385 | 76.4767 | 0.4866 | 2a5b69abd2772c05 |
| ref | default, sha 31e4106a | 20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37 | 2 | 6.533733367919922 | 6.888776779174805 | 6.705591678619385 | 0.520987 | 0.528727 | 0.540135 | 76.3253 | 0.4482 | (no weights stored) |

val_loss per epoch (0-7):

| run | e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7 |
|---|---|---|---|---|---|---|---|---|
| D1 = D2 = D3 | 6.706891059875488 | 6.531252384185791 | 6.58738374710083 | 6.7351884841918945 | 7.083346843719482 | 7.872701168060303 | 8.378256797790527 | 9.1908597946167 |
| N1 | 6.706021785736084 | 6.531994819641113 | 6.574381351470947 | 6.779678821563721 | 7.218871116638184 | 7.884880542755127 | 8.618901252746582 | 9.199002265930176 |
| N2 | 6.705410480499268 | 6.529294490814209 | 6.58452033996582 | 6.834145545959473 | 7.064458847045898 | 7.908143520355225 | 8.448095321655273 | 9.133370399475098 |
| N3 | 6.706324100494385 | 6.533414363861084 | 6.591915130615234 | 6.738366603851318 | 7.070800304412842 | 7.963460445404053 | 8.403914451599121 | 9.153634071350098 |
| ref | 6.705591678619385 | 6.533733367919922 | 6.569685935974121 | 6.768078804016113 | 7.142280578613281 | 7.834023475646973 | 8.50790023803711 | 9.141321182250977 |

### Spread per mode (3 runs each)

| number | det: range | det: sd | default: range | default: sd |
|---|---|---|---|---|
| AUC h0 | 0 | 0 | 0.000148 | 0.000074 |
| AUC h1 | 0 | 0 | 0.000181 | 0.000100 |
| AUC h2 | 0 | 0 | 0.000794 | 0.000397 |
| CRPS h1 | 0 | 0 | 0.1326 | 0.0733 |
| served (best) val_loss | 0 | 0 | 0.00412 | 0.00209 |
| val_loss at epoch 6 | 0 | 0 | 0.215 | 0.113 |
| served epoch | 2, 2, 2 | | 2, 2, 2 | |

## Verdict on bit-identity

- **The deterministic mode is bit-identical across the 3 processes.**
  - Every val_loss matches to the last printed digit, and so does every epoch-0 loss.
  - The losses in `steps.jsonl` and the calibrated loss weights in `preflight.json` match.
  - All scores match, and the served weights hash the same: 0efb52a85ed0a88d in all three.
- **The default mode is not reproducible.**
  - The first logged training loss (step 10) already differs in the 5th significant digit: 7.402038, 7.402004 and
    7.401924, against 7.402322 in the deterministic runs.
  - The calibrated loss weights differ too, for example `LAMBDA_SHORT` effective 0.7441041 against 0.7441027.
  - The gap grows with training: 0.004 in val_loss at the served epoch 2, and 0.2 at epoch 6.
- **The size of the default-mode noise on this cell** is small at the served epoch, because this cell serves epoch 2:
  - the AUC range is at most 0.0008 (h2), and the CRPS h1 range is 0.13 (0.17%);
  - that is far below the seed noise of D-070 (within-fold seed sd of h1 AUC 0.025), and below the 0.035 run-to-run
    AUC gaps that acc_recheck_v1 saw on other setups with later served epochs.
  - The run-to-run noise therefore depends on how late the served epoch is, and this one cell does not bound it in
    general.
- **The stored reference cell** (default mode, another sha) sits inside or next to the default-mode spread, as run-to-run
  noise would.

## Where the default runs diverge (point 2)

- **The data is identical.** The fitted scaler (`scaler.joblib`, sha 8b772b20... in all six runs) and the out-of-sample
  bars and anchors in `predictions_oos.npz` hash the same in every run.
- **The first difference is in the loss-weight calibration pass before `fit`,** that is, in the first gradient
  evaluations. Its effective weights differ in the 6th-7th significant digit between default runs, and are identical
  between deterministic runs.
- **The cause is the cuDNN-fused GRU** (the CudnnRNN kernels, forward and backward) in the Bi-GRU of
  `models/gru_attention.py`, as NT-114 found. The GRU kernel is the only change between the modes. Op determinism,
  already on in every run, does not cover it.

## Cost of the deterministic mode (indicative, not D-018 evidence)

Other agents loaded the CPU throughout (system CPU median 33-74% during the runs). Interleaved pairs:

| pair | det s/step | default s/step | ratio | det train_s | default train_s | CPU median during (det / default) |
|---|---|---|---|---|---|---|
| 1 | 0.6228 | 0.5201 | 1.20 | 341 | 307 | 45% / 63% |
| 2 | 0.6001 | 0.4399 | 1.36 | 359 | 222 | 53% / 33% |
| 3 | 0.7185 | 0.4866 | 1.48 | 435 | 225 | 74% / 47% |
| mean | 0.647 | 0.482 | 1.34 | 378 | 251 | |

- The deterministic mode costs about +20% to +48% per step here, +34% on the mean.
- The stored reference trained the default at 0.4482 s/step, under an unrecorded load.
- A re-measure on a quiet CPU is needed before this counts for D-018.

## GPU time

2,372 s (39.5 min) of run wall time (preflight, training and scoring) for the six runs, against the 60-minute cap.
Waiting for a quiet CPU (about 25 min) is not counted.
