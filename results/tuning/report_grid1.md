# Post-processing tuning, fold `temporal`

Created 2026-12-23 18:26:00. 15 validation cases. Objective: `mean_dice`. Grid: liver threshold [0.4, 0.5, 0.6], tumour threshold [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7], minimum tumour size [0.0, 50.0, 100.0, 250.0, 500.0, 1000.0] mm3 (234 settings per model set).

Checkpoints: `final` epoch 200, TTA axes [1, 2]; `best` epoch 169, TTA axes [1, 2].

## Decision

- `final`: best setting `final__liver0.40_tumour0.10_min0`. Tumour Dice 54.04 -> 57.44 on the same cases, 57.36 with leave-one-out (better on 11 cases, worse on 3). **Tuned setting recommended.**
- `best`: best setting `best__liver0.40_tumour0.10_min1000`. Tumour Dice 61.81 -> 64.05 on the same cases, 64.05 with leave-one-out (better on 10 cases, worse on 4). **Tuned setting recommended.**
- `final+best`: best setting `final+best__liver0.40_tumour0.10_min1000`. Tumour Dice 57.42 -> 63.66 on the same cases, 63.66 with leave-one-out (better on 12 cases, worse on 2). **Tuned setting recommended.**

Deployed model type: `final`. Recommended for the submission: liver threshold 0.40, tumour threshold 0.10, minimum tumour size 0 mm3, TTA axes [1, 2]. Apply it with `bash server/export_tuned.sh`.

## Mean metrics (quick evaluation, %)

Sanity check: the validation run at the end of training gave liver Dice 95.14 and tumour Dice 54.04; the `default` row of `final` below must match it up to float16 rounding of the cached probabilities.

| Model set | Setting | Liver Dice | Tumour Dice | Tumour burden MSE (x100) |
| --- | --- | ---: | ---: | ---: |
| final | default liver0.50_tumour0.50_min0 | 95.14 | 54.04 | 0.639 |
| final | tuned, same cases liver0.40_tumour0.10_min0 | 95.21 | 57.44 | 0.436 |
| final | tuned, leave-one-out | 95.14 | 57.36 | 0.433 |
| best | default liver0.50_tumour0.50_min0 | 95.11 | 61.81 | 0.527 |
| best | tuned, same cases liver0.40_tumour0.10_min1000 | 95.24 | 64.05 | 0.460 |
| best | tuned, leave-one-out | 95.24 | 64.05 | 0.460 |
| final+best | default liver0.50_tumour0.50_min0 | 95.20 | 57.42 | 0.547 |
| final+best | tuned, same cases liver0.40_tumour0.10_min1000 | 95.35 | 63.66 | 0.483 |
| final+best | tuned, leave-one-out | 95.35 | 63.66 | 0.483 |

*Leave-one-out* is the honest estimate: each case is scored with the setting chosen on the other cases. *Tuned, same cases* chooses and scores on the same cases and is optimistic.

## Official ATLAS metrics

| Metric | `final__liver0.50_tumour0.50_min0` | `final__liver0.40_tumour0.10_min0` | `best__liver0.50_tumour0.50_min0` | `best__liver0.40_tumour0.10_min1000` | `final+best__liver0.50_tumour0.50_min0` | `final+best__liver0.40_tumour0.10_min1000` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liver Dice (%) | 95.14 | 95.21 | 95.11 | 95.24 | 95.2 | 95.35 |
| Liver Surface Dice (%) | 94.83 | 94.9 | 94.69 | 94.95 | 94.87 | 95.13 |
| Liver ASD (mm) | 1.82 | 1.81 | 1.91 | 1.85 | 1.84 | 1.81 |
| Liver Hausdorff Distance (mm) | 30.27 | 29.76 | 30.67 | 29.75 | 30.25 | 29.7 |
| Tumor Dice (%) | 54.04 | 57.44 | 61.81 | 64.05 | 57.42 | 63.66 |
| Tumor Surface Dice (%) | 48.65 | 53.0 | 56.39 | 58.74 | 51.81 | 59.02 |
| Tumor ASD (mm) | 17.67 | 16.16 | 13.23 | 12.98 | 15.64 | 13.19 |
| Tumor Hausdorff Distance (mm) | 78.57 | 76.08 | 74.82 | 73.61 | 75.16 | 72.88 |
| RMSE on Tumor Burden (%) | 0.639 | 0.436 | 0.527 | 0.46 | 0.547 | 0.483 |

## Tumour Dice per case, deployed model set `final` (%)

| Case | Default | Tuned (same cases) | Leave-one-out | Setting chosen without this case |
| --- | ---: | ---: | ---: | --- |
| im5 | 0.18 | 1.14 | 0.00 | liver0.40_tumour0.10_min1000 |
| im8 | 85.96 | 89.69 | 89.69 | liver0.40_tumour0.10_min0 |
| im9 | 25.36 | 37.11 | 37.11 | liver0.40_tumour0.10_min0 |
| im11 | 76.39 | 77.39 | 77.39 | liver0.40_tumour0.10_min0 |
| im13 | 78.22 | 81.03 | 81.03 | liver0.40_tumour0.10_min0 |
| im18 | 17.15 | 22.35 | 22.35 | liver0.40_tumour0.10_min0 |
| im37 | 41.99 | 39.82 | 39.82 | liver0.40_tumour0.10_min0 |
| im38 | 59.51 | 63.05 | 63.05 | liver0.40_tumour0.10_min0 |
| im43 | 91.53 | 94.97 | 94.97 | liver0.40_tumour0.10_min0 |
| im45 | 95.20 | 93.09 | 93.09 | liver0.40_tumour0.10_min0 |
| im49 | 27.31 | 33.62 | 33.62 | liver0.40_tumour0.10_min0 |
| im51 | 0.00 | 0.00 | 0.00 | liver0.40_tumour0.10_min0 |
| im53 | 55.87 | 65.82 | 65.82 | liver0.50_tumour0.10_min0 |
| im56 | 84.17 | 85.36 | 85.36 | liver0.40_tumour0.10_min0 |
| im57 | 71.77 | 77.11 | 77.11 | liver0.40_tumour0.10_min0 |

## Caveats

- 15 cases only: one case moves the mean tumour Dice by up to 6.7 points.
- The thresholds are tuned on the `final` model (trained without these cases) and then applied to the model of fold `all`, which was trained on all 60 cases. This transfer is usual practice but not measured.
- The quick metrics follow the challenge definitions of Dice and tumour burden; distances (ASSD, Hausdorff, surface Dice) come only from the official evaluator.
