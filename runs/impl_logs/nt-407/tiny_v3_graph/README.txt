git rev-parse HEAD: 104857052b96c5c325364cb7d1f3047b738c3d4e
command (graph mode, CPU, NT_PREFLIGHT_CENSUS=skip): neural-trade lr-range tiny.yaml --data-end 2025-10-12T22:00:00 --seeds 3 --lr-min 1e-4 --lr-max 1.0 --steps-per-decade 4 --other-group frozen --curve eval
stdout:
[
  {
    "run_dir": "runs_v3_final\\20261205T092427Z-10485705-c67223b2-lr-range-20251012T2200-s3",
    "identity": "8b07f201be257497",
    "data_end": "2025-10-12T22:00:00",
    "seed": 3,
    "groups": {
      "main": {
        "status": "ok",
        "steps": 16,
        "lr_at_min": 0.005623413251903491,
        "lr_diverge": 0.5623413251903492,
        "band": {
          "lower": 0.0005623413251903491,
          "lower_k": 7,
          "lower_censored": false,
          "upper": 0.18744710839678305,
          "upper_k": 15,
          "upper_censored": false
        },
        "descent": 0.15127844353908412,
        "rebound": 0.25592829967232994,
        "frozen_group_unchanged": true
      },
      "indicator": {
        "status": "no_descent",
        "steps": 17,
        "lr_at_min": 1.0,
        "lr_diverge": null,
        "band": {
          "lower": null,
          "lower_k": null,
          "lower_censored": false,
          "upper": 0.3333333333333333,
          "upper_k": null,
          "upper_censored": true
        },
        "descent": 0.0027801029654846133,
        "rebound": 0.0,
        "frozen_group_unchanged": true
      }
    },
    "timing": {
      "total_s": 62.2291098999558,
      "gpu_part_s": 60.62361340003554,
      "sec_per_step": 0.20961470002657734,
      "trace_s": 32.78989059993182
    }
  }
]
