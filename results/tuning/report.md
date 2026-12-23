# Post-processing tuning, fold `temporal`

Created 2026-12-23 18:46:12. 15 validation cases. Objective: `mean_dice`. Grid: liver threshold [0.3, 0.35, 0.4, 0.45, 0.5], tumour threshold [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.5], minimum tumour size [0.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] mm3 (270 settings per model set).

Checkpoints: `final` epoch 200, TTA axes [1, 2]; `best` epoch 169, TTA axes [1, 2].

## Decision

- `final`: best setting `final__liver0.40_tumour0.05_min0`. Tumour Dice 54.04 -> 58.37 on the same cases, 58.21 with leave-one-out (better on 11 cases, worse on 3). **Tuned setting recommended.**
- `best`: best setting `best__liver0.35_tumour0.05_min2000`. Tumour Dice 61.81 -> 64.59 on the same cases, 64.42 with leave-one-out (better on 10 cases, worse on 4). **Tuned setting recommended.**
- `final+best`: best setting `final+best__liver0.40_tumour0.05_min2000`. Tumour Dice 57.42 -> 64.41 on the same cases, 64.33 with leave-one-out (better on 12 cases, worse on 2). **Tuned setting recommended.**

Deployed model type: `final`. Recommended for the submission: liver threshold 0.40, tumour threshold 0.05, minimum tumour size 0 mm3, TTA axes [1, 2]. Apply it with `bash server/export_tuned.sh`.

## Mean metrics (quick evaluation, %)

Sanity check: the validation run at the end of training gave liver Dice 95.14 and tumour Dice 54.04; the `default` row of `final` below must match it up to float16 rounding of the cached probabilities.

| Model set | Setting | Liver Dice | Tumour Dice | Tumour burden MSE (x100) |
| --- | --- | ---: | ---: | ---: |
| final | default liver0.50_tumour0.50_min0 | 95.14 | 54.04 | 0.639 |
| final | tuned, same cases liver0.40_tumour0.05_min0 | 95.22 | 58.37 | 0.381 |
| final | tuned, leave-one-out | 95.15 | 58.21 | 0.378 |
| best | default liver0.50_tumour0.50_min0 | 95.11 | 61.81 | 0.527 |
| best | tuned, same cases liver0.35_tumour0.05_min2000 | 95.27 | 64.59 | 0.470 |
| best | tuned, leave-one-out | 95.22 | 64.42 | 0.463 |
| final+best | default liver0.50_tumour0.50_min0 | 95.20 | 57.42 | 0.547 |
| final+best | tuned, same cases liver0.40_tumour0.05_min2000 | 95.36 | 64.41 | 0.476 |
| final+best | tuned, leave-one-out | 95.28 | 64.33 | 0.474 |

*Leave-one-out* is the honest estimate: each case is scored with the setting chosen on the other cases. *Tuned, same cases* chooses and scores on the same cases and is optimistic.

## Official ATLAS metrics

| Metric | `final__liver0.50_tumour0.50_min0` | `final__liver0.40_tumour0.05_min0` | `best__liver0.50_tumour0.50_min0` | `best__liver0.35_tumour0.05_min2000` | `final+best__liver0.50_tumour0.50_min0` | `final+best__liver0.40_tumour0.05_min2000` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liver Dice (%) | 95.14 | 95.22 | 95.11 | 95.27 | 95.2 | 95.36 |
| Liver Surface Dice (%) | 94.83 | 94.91 | 94.69 | 95.0 | 94.87 | 95.14 |
| Liver ASD (mm) | 1.82 | 1.81 | 1.91 | 1.84 | 1.84 | 1.81 |
| Liver Hausdorff Distance (mm) | 30.27 | 29.76 | 30.67 | 29.37 | 30.25 | 29.67 |
| Tumor Dice (%) | 54.04 | 58.37 | 61.81 | 64.59 | 57.42 | 64.41 |
| Tumor Surface Dice (%) | 48.65 | 54.21 | 56.39 | 59.12 | 51.81 | 59.92 |
| Tumor ASD (mm) | 17.67 | 15.14 | 13.23 | 12.37 | 15.64 | 12.42 |
| Tumor Hausdorff Distance (mm) | 78.57 | 79.64 | 74.82 | 72.05 | 75.16 | 70.36 |
| RMSE on Tumor Burden (%) | 0.639 | 0.381 | 0.527 | 0.47 | 0.547 | 0.476 |

## Tumour Dice per case, deployed model set `final` (%)

| Case | Default | Tuned (same cases) | Leave-one-out | Setting chosen without this case |
| --- | ---: | ---: | ---: | --- |
| im5 | 0.18 | 2.33 | 0.00 | liver0.40_tumour0.05_min1000 |
| im8 | 85.96 | 90.69 | 90.69 | liver0.40_tumour0.05_min0 |
| im9 | 25.36 | 40.20 | 40.20 | liver0.40_tumour0.05_min0 |
| im11 | 76.39 | 77.63 | 77.63 | liver0.40_tumour0.05_min0 |
| im13 | 78.22 | 81.27 | 81.27 | liver0.40_tumour0.05_min0 |
| im18 | 17.15 | 24.15 | 24.15 | liver0.40_tumour0.05_min0 |
| im37 | 41.99 | 39.15 | 39.15 | liver0.40_tumour0.05_min0 |
| im38 | 59.51 | 64.30 | 64.30 | liver0.40_tumour0.05_min0 |
| im43 | 91.53 | 95.57 | 95.57 | liver0.40_tumour0.05_min0 |
| im45 | 95.20 | 92.02 | 92.02 | liver0.40_tumour0.05_min0 |
| im49 | 27.31 | 35.59 | 35.59 | liver0.40_tumour0.05_min0 |
| im51 | 0.00 | 0.00 | 0.00 | liver0.40_tumour0.05_min0 |
| im53 | 55.87 | 68.66 | 68.66 | liver0.50_tumour0.05_min0 |
| im56 | 84.17 | 85.49 | 85.49 | liver0.40_tumour0.05_min0 |
| im57 | 71.77 | 78.47 | 78.47 | liver0.40_tumour0.05_min0 |

## Caveats

- 15 cases only: one case moves the mean tumour Dice by up to 6.7 points.
- The thresholds are tuned on the `final` model (trained without these cases) and then applied to the model of fold `all`, which was trained on all 60 cases. This transfer is usual practice but not measured.
- The quick metrics follow the challenge definitions of Dice and tumour burden; distances (ASSD, Hausdorff, surface Dice) come only from the official evaluator.
