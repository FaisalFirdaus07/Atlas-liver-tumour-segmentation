# ATLAS: liver and tumour segmentation on contrast-enhanced MRI

Code for the ATLAS challenge (A Tumour and Liver Automatic Segmentation): segmentation of the whole liver and of hepatocellular carcinoma (HCC) on contrast-enhanced MRI (CE-MRI). It covers the full pipeline: preprocessing, training of a region-based 3D U-Net on a GPU server, evaluation with the nine official challenge metrics, and a CPU-only Docker container for the submission.

> **Status (December 2026):** the shortened training (200 epochs, two runs) is finished. On the 15 cases of the temporal validation split, an ensemble of two checkpoints with tuned postprocessing reaches a liver Dice of 95.4 % and a tumour Dice of 64.4 % (64.3 % when the postprocessing is chosen with leave-one-case-out cross-validation). See [Results](#results) and the [technical report](report/ATLAS_Technical_Report.pdf).

> **Group project, training not complete.** This work was done as a group project by Faisal Firdaus and Salahuddin Yusuf Zhafran Fajr (Université Bourgogne Europe). Because of limited time on a shared GPU server, the training is shorter than planned: each model ran for 200 epochs instead of the configured 300 (nnU-Net uses 1000), and only two runs were made (`temporal` and `all`) instead of the five-fold cross-validation that `splits.json` already defines. The results below reflect this shortened training, not the final performance of the method.

> **Training runs on a GPU server only.** `train.py` stops with an error when no CUDA GPU is visible, so a model is never trained on a laptop by accident. The laptop is only used to upload code, download results and test the Docker image (CPU inference).

## Highlights

- Anisotropic, region-based 3D U-Net (6 levels, 16.6 million parameters) with deep supervision. Its sigmoid outputs are the two structures the challenge scores: whole liver and tumour.
- Fixed patient-level splits in `splits.json`: 5-fold cross-validation, plus a temporal split that validates on the 15 most recent cases, closer to the recent test set.
- Training that survives out-of-memory errors on 11 GB GPUs (Tesla K80): micro-batches, activation checkpointing, waiting for a busy GPU, and checkpoints that resume.
- Evaluation with the nine official ATLAS metrics.
- Postprocessing (liver and tumour thresholds, minimum tumour volume) chosen by a grid search that is checked with leave-one-case-out cross-validation: tumour Dice 57.4 → 64.3 % on the temporal validation, with all nine metrics improved.
- CPU-only Docker container in the organisers' layout that runs offline within the 32 GB memory limit (peak about 1.4 GB).

## Contents

1. [Results](#results)
2. [Pipeline and flowcharts](#pipeline-and-flowcharts)
3. [Repository layout](#repository-layout)
4. [Data](#data)
5. [Workflow at a glance](#workflow-at-a-glance)
6. [Step by step](#step-by-step)
7. [Out-of-memory handling](#out-of-memory-handling)
8. [Method](#method)
9. [Run time](#run-time)
10. [Testing](#testing)
11. [Troubleshooting](#troubleshooting)
12. [License and citation](#license-and-citation)

## Results

Two runs were trained with the same configuration for 200 epochs: `temporal` (45 cases acquired before 2019, validated on the 15 cases from 2019–2020, the closest proxy for the more recent test set) and `all` (all 60 cases, no validation). All numbers below come from the 15 temporal validation cases and the organisers' metric script.

| Metric | Epoch 200, default | Ensemble, default | Ensemble, tuned |
| --- | ---: | ---: | ---: |
| Liver Dice (%) | 95.14 | 95.20 | **95.36** |
| Liver surface Dice (%) | 94.83 | 94.87 | **95.14** |
| Liver ASSD (mm) | 1.82 | 1.84 | **1.81** |
| Liver Hausdorff (mm) | 30.27 | 30.25 | **29.67** |
| Tumour Dice (%) | 54.04 | 57.42 | **64.41** |
| Tumour surface Dice (%) | 48.65 | 51.81 | **59.92** |
| Tumour ASSD (mm) | 17.67 | 15.64 | **12.42** |
| Tumour Hausdorff (mm) | 78.57 | 75.16 | **70.36** |
| Tumour burden "RMSE" | 0.639 | 0.547 | **0.476** |

*Ensemble*: last checkpoint (epoch 200) and best-EMA checkpoint (epoch 169) of the temporal run, probabilities averaged. *Default*: thresholds 0.5, no minimum tumour volume. *Tuned*: liver threshold 0.40, tumour threshold 0.05, tumour components below 2000 mm³ removed.

- **The gain holds under cross-validation.** Choosing the setting and scoring it on the same 15 cases is optimistic. With leave-one-case-out (setting chosen on 14 cases, applied to the 15th) the tuned ensemble reaches a tumour Dice of 64.33 %, better than the default on 12 cases and worse on 2.
- **The last epochs over-fit.** The validation loss stops falling after about 60 epochs; the epoch-169 checkpoint alone has a tumour Dice of 61.8 % against 54.0 % for epoch 200.
- **Small tumours remain the main weakness.** The tumour of case im51 (0.12 % of the liver) is missed, and the optimal threshold of 0.05 shows that the tumour probabilities are poorly calibrated.

![Training curves of the temporal run](report/fig1_training_curves.png)

![Mean tumour Dice against the tumour threshold](report/fig2_tumour_threshold.png)

**Submitted container.** It averages two models: fold `all` at epoch 200 and the best-EMA checkpoint of the temporal fold (epoch 169), with the tuned postprocessing above. This exact ensemble cannot be validated, because fold `all` has seen every labelled case. In Docker (`--network none --memory 32g`) it segments one image in 5 to 8.5 minutes on a 12-thread laptop CPU (303 to 494 s measured on three images). The weights (`my_network.pt`, 126.5 MB) are larger than GitHub's 100 MB file limit and are attached to the [releases](../../releases) instead.

**Files.** `results/training/` holds the configuration, `training_log.csv` and curves of both runs, and the full-volume validation metrics of the temporal run. Runs that were resumed after a stop repeat a few epochs in `training_log.csv`; the last row of each epoch is the one that continued. `results/tuning/` holds the tuning reports of both search rounds, the grid and leave-one-out results, and the official metrics of the chosen settings. The method and its limitations are described in the [technical report](report/ATLAS_Technical_Report.pdf).

## Pipeline and flowcharts

The pipeline diagram shows where each stage runs. The two flowcharts use the standard symbols: a rounded terminal for start and end, a parallelogram for data that goes in or comes out, a rectangle for a process step and a diamond for a decision. A single page with all three figures, the table of stages and the commands is in [`docs/pipeline.html`](docs/pipeline.html); download it and open it in a browser.

**Pipeline.** Data flows through four places (laptop, server, GPU node with 2 × Tesla K80, Docker on the laptop CPU), and only the GPU node trains. Only the temporal fold has validation cases, so the tuning uses it; the fold trained on all 60 cases joins at export.

<p align="center"><img src="docs/pipeline_diagram.svg" alt="Pipeline diagram from the dataset to the submission, with the place where each stage runs" width="640"></p>

**Flowchart of the project.** Three decisions shaped the result: training resumes from `checkpoint_latest.pt` until 200 epochs are done, the tuned postprocessing is used only if it beats the default by at least 0.5 Dice points under leave-one-out, and the Docker build is fixed until the offline test passes.

<p align="center"><img src="docs/flowchart_project.svg" alt="Flowchart of the project from start to end with three decisions" width="640"></p>

**Inference flowchart.** What `my_network_infer.py` does with one image inside the container.

<p align="center"><img src="docs/flowchart_inference.svg" alt="Flowchart of inference for one image" width="640"></p>

## Repository layout

```text
atlas-liver-tumour-segmentation/
├── atlas_seg/              Python package: preprocessing, network, augmentation, loss, training, inference, evaluation, memory
├── preprocess.py           reorientation, crop, normalisation, resampling -> data/preprocessed/
├── train.py                training of one fold (GPU only)
├── predict.py              inference on one file or one folder (CPU or GPU)
├── evaluate.py             quick metrics + the nine official ATLAS metrics
├── export_model.py         trained weights -> Docker submission folder
├── tune_postprocess.py     grid search of thresholds and minimum tumour volume, with leave-one-out
├── benchmark_gpu.py        seconds per iteration and GPU memory, before training
├── check_env.py            checks PyTorch, CUDA and sm_37 (K80) support
├── requirements-train.txt  package versions for the server
├── docker/                 CPU container template (Dockerfile, my_network_infer.py, unet.py, ...)
├── server/                 bash scripts for the server
├── local/                  PowerShell scripts for the laptop (Windows)
├── results/                training logs, curves, validation metrics and tuning reports
├── docs/                   pipeline diagram, flowcharts (SVG) and a one-page overview (HTML)
└── report/                 technical report (PDF) and its figures
```

Folders created on the server while working: `.venv/` and `.miniforge3/` (environment), `data/` (dataset and preprocessed data), `experiments/` (checkpoints, logs, validation), `logs/` and `submission/`. None of them belongs in the repository (see `.gitignore`).

## Data

The data are not included. Get the ATLAS training set (`atlas-train-dataset-1.0.1.zip`, 623 MB: 60 CE-MRI volumes with labels and the official metric scripts) from the [ATLAS challenge website](https://atlas-challenge.u-bourgogne.fr). The organisers distribute it under the CC BY-NC-SA 4.0 licence. Put the zip next to the project folder, or pass its path with `-DatasetZip`, before running the upload script.

## Workflow at a glance

| Step | Where | Command | Result |
| --- | --- | --- | --- |
| 1 | Laptop (PowerShell) | `local\upload_to_server.ps1` | code and dataset in the project folder on the server |
| 2 | Server | `bash server/setup_env.sh` | Python environment `.venv` (torch 1.12.1+cu113) |
| 3 | Server | `bash server/prepare_data.sh` | training data in `data/preprocessed/` |
| 4 | GPU node | `python benchmark_gpu.py` | GPU speed and memory (optional) |
| 5 | GPU node | `bash server/run_default.sh` | two trainings in parallel (GPU 0 and GPU 1) |
| 6 | GPU node | `bash server/status.sh` | training progress |
| 7 | GPU node | `bash server/tune.sh temporal 0` | postprocessing chosen on the temporal validation |
| 8 | Server | `bash server/export.sh` | `submission/atlas-docker.tar.gz` |
| 9 | Laptop | `local\download_from_server.ps1` | Docker folder on the laptop |
| 10 | Laptop | `local\build_and_test_docker.ps1` | Docker image tested offline |
| 11 | Laptop | `local\download_all_results.ps1` | every checkpoint, log and result, with a SHA-256 manifest |

## Step by step

In the commands below, replace `<user>`, `<ssh-host>` and `<remote-dir>` with your login, the SSH host of your server and the absolute path of the project folder on it (for example `/home/<user>/atlas_project`).

### 1. Upload the code and the dataset (laptop)

```powershell
cd atlas-liver-tumour-segmentation
powershell -ExecutionPolicy Bypass -File local\upload_to_server.ps1 -RemoteUser <user> -RemoteHost <ssh-host> -RemoteDir <remote-dir>
```

- The script packs the code and sends it, together with `atlas-train-dataset-1.0.1.zip`, with `scp`. It then unpacks everything into `<remote-dir>` on the server.
- Without an SSH key, the password is asked twice (`scp`, then `ssh` to unpack). Run the script once with `-SetupSshKey` to install a key and stop typing passwords.
- To send code changes only, without the dataset, add `-CodeOnly`.
- Code files with the same name on the server are replaced. Data, environment and training results on the server are not touched.

### 2. Python environment (server)

```bash
ssh <user>@<ssh-host>
cd <remote-dir>
bash server/setup_env.sh
```

- The Tesla K80 has compute capability 3.7 (sm_37). Recent PyTorch builds no longer include sm_37 kernels, so the script installs **torch 1.12.1+cu113** (works with driver 470 / CUDA 11.4 and with glibc 2.17 on CentOS 7), with numpy 1.23.5, scipy 1.10.1 and nibabel 5.1.0.
- The system Python of CentOS 7 is too old (3.6). If no Python 3.8–3.10 is found, the script installs Miniforge and Python 3.10 inside the project folder (`.miniforge3/`).
- Needs Internet access, about 10–20 minutes and about 6 GB of disk space.

Then, on the GPU node:

```bash
cd <remote-dir>
source .venv/bin/activate
python check_env.py
```

Every GPU must pass the `conv3d test`, and the last line must read `=> Environment OK for training.`

### 3. Preprocessing (server)

```bash
bash server/prepare_data.sh
```

- Unzips the dataset (once) and runs `preprocess.py` with 8 CPU processes (change it with `WORKERS=16 bash server/prepare_data.sh`). About 5–15 minutes, no GPU needed.
- Output in `data/preprocessed/`: normalised volumes (`imX.npy`), labels (`imX_seg.npy`), sampling locations (`imX_locs.npz`) and `splits.json`.

Available splits:

| Fold | Training | Validation | Purpose |
| --- | --- | --- | --- |
| `0` to `4` | 48 cases | 12 cases | random 5-fold cross-validation (seed 12345) |
| `temporal` | 45 cases (before 2019) | 15 cases (2019–2020) | estimate of the score on the test set (the 30 most recent patients) |
| `all` | 60 cases | none | final model for the submission |

### 4. GPU benchmark (optional, recommended)

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python benchmark_gpu.py
```

The script measures seconds per iteration and peak memory for several network widths (`--base-features 16 24 32`) and patch sizes, then estimates the training time (300 epochs × 250 iterations). A combination that does not fit is retried as during training: micro-batch 1, then micro-batch 1 with activation checkpointing (column `mode`). Add `--all-modes` to measure all three modes.

Pick the largest configuration that fits in 11 GB per GPU in normal mode (`batch 2`). Defaults of `train.py`: base 16, patch 64 × 160 × 160, batch 2.

### 5. Training (GPU node)

```bash
bash server/run_default.sh
```

- GPU 0 trains fold `temporal` (validation score for the report).
- GPU 1 trains fold `all` (model for the submission).
- Both run under `nohup`, so you can log out. Logs are in `logs/train_fold_<fold>.log`.

For one fold only: `bash server/train.sh <fold> <gpu> [options]`, for example `bash server/train.sh 0 0` or `bash server/train.sh all 1 --epochs 200`.

Most used `train.py` options:

| Option | Default | Description |
| --- | --- | --- |
| `--epochs` | 300 | number of epochs |
| `--iters-per-epoch` | 250 | iterations per epoch |
| `--batch-size` | 2 | batch size |
| `--patch-size Z Y X` | 64 160 160 | patch size in voxels |
| `--base-features` | 16 | number of features at the first level |
| `--lr` | 0.01 | initial learning rate |
| `--workers` | 8 | DataLoader processes (augmentation runs on the CPU) |
| `--config file.json` | none | overrides other values of `atlas_seg/config.py` |
| `--multi-gpu` | off | DataParallel over all visible GPUs |
| `--no-final-validation` | off | skips full-volume inference after training |
| `--accumulate N` | 1 | splits every batch into N micro-batches from the start (less memory, same batch size) |
| `--grad-checkpointing` | off | activation checkpointing from the start (much less memory, about 30 % slower) |
| `--oom-max-wait MIN` | 120 | how long to wait when another process holds GPU memory (0 = no waiting) |

The last three options rarely need changing, because out-of-memory errors are handled automatically (see [Out-of-memory handling](#out-of-memory-handling)).

### 6. Monitor, stop and resume

```bash
bash server/status.sh                   # GPUs + last lines of every log
tail -f logs/train_fold_all.log         # follow one log
kill $(cat logs/train_fold_all.pid)     # stop one training
```

- Every epoch prints the loss, the liver and tumour pseudo-Dice on validation patches, its EMA, the duration and the estimated time left (ETA).
- Curves are in `experiments/unet3d_regions/fold_<fold>/progress.png`. The numbers, including the memory mode and the number of out-of-memory errors per epoch, are in `training_log.csv`.
- `checkpoint_latest.pt` is saved every epoch. If training stops (server reboot, killed process, or a CPU-time limit on a shared interactive node), run the same command again: `train.sh` always passes `--resume`, and a fold that is running or finished is not started twice.
- Automatic restart after a crash exists but is **off by default**, because shared interactive nodes often limit CPU time. Enable it with `AUTO_RESTART=1 bash server/run_default.sh ...` only where the server administrators allow long runs, or inside a batch job.
- Lines that start with `[oom]` mark an out-of-memory error that was handled automatically; `status.sh` also counts them. See [Out-of-memory handling](#out-of-memory-handling).

### 7. Evaluation

For folds with validation cases (`0` to `4`, and `temporal`), `train.py` predicts the full validation volumes after training and computes the nine official metrics. The results are in `experiments/unet3d_regions/fold_<fold>/validation/metrics_summary.json`.

Manual evaluation, for example of another checkpoint:

```bash
python predict.py -m experiments/unet3d_regions/fold_temporal/checkpoint_best.pt \
    -i <image_folder> -o <prediction_folder>
python evaluate.py --pred <prediction_folder> --labels data/atlas-train-dataset-1.0.1/train/labelsTr \
    --metrics-dir data/atlas-train-dataset-1.0.1/metric_calculation
```

`evaluate.py` only scores predictions `imX.nii.gz` that have a label `lbX.nii.gz`.

| Metric | Structure | Better when |
| --- | --- | --- |
| Dice (%) | whole liver, tumour | higher |
| Surface Dice at 5 mm (%) | whole liver, tumour | higher |
| Average symmetric surface distance (mm) | whole liver, tumour | lower |
| Hausdorff distance (mm) | whole liver, tumour | lower |
| "RMSE" of tumour burden (%) | patient | lower |

**Note:** despite its name, the official "RMSE" is the mean squared difference of tumour burden (MSE), multiplied by 100.

### 8. Tune the postprocessing (GPU node)

The default thresholds (0.5) proved too strict for the tumour. `tune_postprocess.py` chooses the liver threshold, the tumour threshold and the minimum tumour volume on the validation cases of one fold:

```bash
bash server/tune.sh temporal 0            # fold, GPU; default grid
bash server/tune.sh temporal 0 --liver-thresholds 0.3 0.35 0.4 0.45 0.5 \
    --tumour-thresholds 0.05 0.075 0.1 0.125 0.15 0.2 0.3 0.4 0.5 \
    --min-tumour-mm3 0 500 1000 2000 4000 8000      # grid of the results above (270 settings)
```

- The probabilities of each checkpoint (`final` and `best` by default) and of their ensemble are computed once and cached; the grid is then evaluated on the CPU. The fast copy of the postprocessing used for the search is checked voxel by voxel against `atlas_seg/postprocess.py`.
- The objective is the mean of liver and tumour Dice, averaged over neighbouring tumour thresholds so that a stable plateau wins over an isolated peak. The choice is repeated with leave-one-case-out cross-validation, and a tuned setting is accepted only if it beats the default by at least 0.5 Dice points (`--min-gain`).
- The chosen settings are scored with the organisers' metric script. Output in `experiments/unet3d_regions/fold_temporal/tuning/`: `report.md`, `recommended_postprocess.json`, CSV files and `tuning_curve.png`.
- A checkpoint trained on one of the validation cases is refused, unless `--allow-leak` is given.

### 9. Export the submission (server)

```bash
bash server/export.sh                  # model of fold all
bash server/export.sh all temporal     # ensemble of two models (CPU inference takes twice as long)
```

The output is `submission/atlas-docker/` (same structure as the organisers' template), `submission/atlas-docker.tar.gz` and `submission/results_summary.tar.gz` (logs, curves and validation metrics for the report). If the submission folder already exists, run `FORCE=1 bash server/export.sh`.

`bash server/export_tuned.sh all temporal` builds an ensemble of the last checkpoints with the settings of `recommended_postprocess.json`. The submitted container was exported directly, because it combines the last checkpoint of fold `all` with the best checkpoint of the temporal fold:

```bash
.venv/bin/python export_model.py \
    -c experiments/unet3d_regions/fold_all/checkpoint_final.pt \
    -c experiments/unet3d_regions/fold_temporal/checkpoint_best.pt \
    --thresholds 0.40 0.05 --min-tumour-mm3 2000 -o submission/atlas-docker-ensemble \
    --sample-image data/atlas-train-dataset-1.0.1/train/imagesTr/im0.nii.gz
```

### 10. Download and test the Docker image (laptop)

Docker Desktop must be running.

```powershell
powershell -ExecutionPolicy Bypass -File local\download_from_server.ps1 -RemoteUser <user> -RemoteHost <ssh-host> -RemoteDir <remote-dir>
powershell -ExecutionPolicy Bypass -File local\build_and_test_docker.ps1 -DockerDir "<atlas-docker path printed by the download script>"
```

- The download goes into a new folder `submission_<date_time>\` and never overwrites an existing one.
- The Docker test runs as it does at the organisers: no network (`--network none`), at most 32 GB of memory, CPU only, on the sample image `MRIImages\im0.nii.gz`. This step is inference only, not training.

To keep a full copy of the training outputs (checkpoints, logs, validation predictions and tuning results, without the tuning caches), with the SHA-256 of every file in `MANIFEST.csv`:

```powershell
powershell -ExecutionPolicy Bypass -File local\download_all_results.ps1 -RemoteUser <user> -RemoteHost <ssh-host> -RemoteDir <remote-dir>
```

### 11. Submission

The `atlas-docker` folder contains the files the organisers ask for:

| File | Content |
| --- | --- |
| `Dockerfile`, `requirements.txt` | CPU image: Python 3.10, PyTorch 2.5.1 (CPU), NumPy, SciPy, NiBabel |
| `my_network_infer.py` | inference script (official command below) |
| `my_network.pt` | trained weights and configuration |
| `unet.py` | network definition |
| `my_network_train.py` | how the network was trained; prints the stored configuration |
| `check_pytorch.py` | PyTorch check |
| `atlas_seg/` | preprocessing, network, inference and postprocessing modules |
| `MRIImages/` | folder for the test images |

Command used by the organisers:

```bash
python3 my_network_infer.py -i MRIImages/name.nii.gz -o MRIImages/output.nii.gz -s my_network.pt
```

Submit in the form the organisers ask for (folder or image). If they want an image file: `docker save atlas_seg -o atlas_seg.tar`. Besides the container, the organisers ask for a technical report and a paper for the REMIA workshop; the [Method](#method) section summarises what both need.

**Note:** the organisers' template uses `ubuntu:23.04`, which is end-of-life: its apt repositories are gone, so `apt-get update` fails. The Dockerfile here uses `python:3.10-slim` with CPU PyTorch, so the build still works and the image is smaller.

## Out-of-memory handling

An out-of-memory (OOM) error on the GPU does not stop training. The failed iteration is repeated with settings that need less memory, in this order:

| Stage | What happens | Effect |
| --- | --- | --- |
| 1. Micro-batches | The batch of 2 is split into 2 micro-batches of 1 patch. Their gradients are summed before one optimiser step (gradient accumulation). | Activation memory roughly halved. Effective batch size and learning rate unchanged; only the batch Dice is computed per micro-batch. |
| 2. Activation checkpointing | Activations inside each block are not stored but recomputed during the backward pass. | Much less activation memory, about 30 % slower. Architecture, loss and gradients unchanged. |
| 3. Waiting | If another process is using the GPU (memory outside PyTorch more than 1 GB above the level of normal training), training waits 2 minutes and tries again. | At most `--oom-max-wait` minutes in a row (default 120). Useful on shared servers. |
| 4. Skipping the batch | The batch is skipped and training goes on with the next one. | After 10 skipped batches in a row, the next failure stops training with exit code 3. The last finished epoch stays in `checkpoint_latest.pt`. |

**Back to normal mode.** After 10 epochs without OOM, training steps back one stage: checkpointing is switched off first, then micro-batches. If OOM returns in that epoch, the wait before the next attempt doubles (20, 40, up to 160 epochs). The active mode is saved in the checkpoint, so `--resume` continues in the same mode.

**Also handled:**

- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` is set by `train.py`, `benchmark_gpu.py` and `server/common.sh` to reduce fragmentation of GPU memory. A value already set in the environment is kept.
- Moving the model to the GPU at the start: on OOM, wait 1 minute and retry (for at most 1 hour).
- Patch validation at every epoch: on OOM, the batch is evaluated one patch at a time; if that still fails, the batch is skipped.
- Full-volume inference on the GPU (final validation, `predict.py --device cuda`): on OOM, the case is repeated with the sliding-window accumulator in CPU RAM, then with the model on the CPU. Only that case moves to the CPU; the next case tries the GPU again.
- CPU inference (Docker and `predict.py`): large arrays are released early and probabilities are resampled one channel at a time. If RAM is still short, the image is processed once more in low-memory mode (float16 probability maps).
- Folder mode (`-i` is a folder): a failing image does not stop the others. At the end, the script lists the failed files and exits with code 1.

**Reading the log.** Lines printed after an OOM error:

```text
[oom] CUDA out of memory. Tried to allocate ... (GPU 0; 11.17 GiB total capacity; ...)
[oom] -> micro-batch 1 of batch 2, activation checkpointing off
epoch   37/300 | ... | GPU mem ... GB | micro-batch 1 | OOM 1, skipped 0
```

The columns `micro_batch`, `checkpointing`, `oom` and `skipped` of `training_log.csv` record the memory mode and the number of OOM errors in every epoch, so they can be reported.

**Starting directly in a low-memory mode**, for example when `benchmark_gpu.py` shows that the chosen configuration only fits with checkpointing:

```bash
bash server/train.sh temporal 0 --grad-checkpointing     # or --accumulate 2
```

**If training stops with exit code 3** (line `[oom] STOP` in the log):

1. Check `nvidia-smi`. If another process uses the same GPU, wait until it ends, then run the same command again; training continues from `checkpoint_latest.pt`.
2. If the GPU is free and OOM still happens, the configuration is too large for 11 GB. Start a new run in another folder with a smaller patch or network. A new folder is needed because a resumed run always uses the configuration stored in its checkpoint.

```bash
EXP_DIR=$PWD/experiments/unet3d_small bash server/train.sh temporal 0 --patch-size 48 160 160
# or --base-features 12; export this run with the same EXP_DIR:
EXP_DIR=$PWD/experiments/unet3d_small bash server/export.sh
```

## Method

### Data

- 60 CE-MRI volumes of HCC patients, with labels 0 background, 1 liver, 2 tumour. Every patient has at least one tumour; tumour burden ranges from 0.12 to 56 %.
- Median voxel spacing 1.04 × 1.04 × 3.0 mm (in-plane 0.68–1.41 mm, slice thickness 2.0–4.0 mm). Intensities vary strongly between scanners.
- The test set holds the 30 most recent patients (mostly Siemens Skyra 3T, with smaller tumours), which is why the `temporal` validation (2019–2020) serves as the score estimate.

### Preprocessing

1. Reorientation to LPS, with axes (z, y, x).
2. Crop to the bounding box of non-zero voxels (2-voxel margin), which removes the area outside the field of view.
3. Per-image z-score normalisation on non-zero voxels, after clipping to the 0.5–99.5 percentiles.
4. Resampling to 3.0 × 1.0 × 1.0 mm (z, y, x): trilinear for the image. For the labels, each region (whole liver, tumour) is interpolated linearly as a mask, then thresholded at 0.5.

### Architecture

- 6-level 3D U-Net with 16-32-64-128-256-320 features (16.6 million parameters); convolution, InstanceNorm and LeakyReLU; strided convolutions for downsampling and transposed convolutions for upsampling.
- Anisotropic: the first level uses 1 × 3 × 3 kernels and the first downsampling is in-plane only (1 × 2 × 2), because the 3 mm slices are much thicker than the 1 mm pixels.
- Region-based sigmoid outputs: whole liver (labels 1 + 2) and tumour (label 2), the structures the challenge scores.
- Deep supervision on the 4 highest resolutions (weights 1, 1/2, 1/4, 1/8, then normalised).

### Training

- Patches of 64 × 160 × 160 voxels (192 × 160 × 160 mm), batch 2, 250 iterations per epoch. The default is 300 epochs; the runs reported here used `--epochs 200`.
- SGD with Nesterov momentum (0.99), initial learning rate 0.01 with poly decay (power 0.9), weight decay 3e-5, gradient clipping at norm 12.
- Loss per region: binary cross-entropy + soft Dice (batch Dice).
- Sampling: 67 % of the patches are centred on foreground and half of those on tumour, with locations drawn per tumour component so that small tumours stay represented.
- nnU-Net-style augmentation (probabilities in brackets): rotation of ±30° in the axial plane and ±10° around the other axes (0.2), scaling 0.8–1.25 (0.2), Gaussian noise (0.1), blur (0.2), brightness (0.15), contrast (0.15), low-resolution simulation (0.25), gamma (0.3), inverted gamma (0.1), and mirroring along all three axes.
- Validation at every epoch on 25 fixed patch batches (pseudo-Dice). `checkpoint_best.pt` follows the EMA of the pseudo-Dice (factor 0.9). The submitted ensemble uses `checkpoint_final.pt` of fold `all` and `checkpoint_best.pt` of the temporal fold (see [Results](#results)).
- No mixed precision on the K80, which has no Tensor Cores; it switches on automatically on GPUs with compute capability 7 or higher.
- Memory: after an OOM error, the batch is split into micro-batches (gradient accumulation), then activation checkpointing is switched on. Checkpointing changes nothing but speed; micro-batches only change the batch Dice, which is then computed per micro-batch. The mode of every epoch is logged in `training_log.csv`.

### Inference and postprocessing

- Sliding window with 50 % overlap and Gaussian weighting. Test-time augmentation by mirroring along the two in-plane axes (4 predictions); sigmoid probabilities are averaged, also across models in an ensemble.
- Probabilities are resampled back to the original grid, then thresholded: 0.5 by default; the submission uses 0.40 for the liver and 0.05 for the tumour, chosen with `tune_postprocess.py`.
- Postprocessing: tumour only inside the liver, and only the largest liver component is kept. Tumour components below a minimum volume can be removed (off by default; 2000 mm³ in the submission). If no tumour voxel passes the threshold, the tumour component with the highest probability is still kept: every ATLAS patient has a tumour, and an empty prediction gives very large Hausdorff and ASSD values in the evaluation script.
- Output in uint8 (0, 1, 2), written with the header and affine of the input image.

## Run time

| Step | Estimate |
| --- | --- |
| Dataset upload (623 MB) | depends on the connection |
| `setup_env.sh` | 10–20 min |
| `prepare_data.sh` | 5–15 min |
| Training one fold on a K80 | about 12.5 min per epoch (2.8 s per iteration, plus validation): the two 200-epoch runs here took 41.5 and 41.8 h |
| Two folds in parallel on 2 GPUs | same as one fold |
| Full-volume validation (15 cases) | about 10–15 min |
| Docker build on the laptop | 5–10 min (downloads about 200 MB of CPU PyTorch) |
| Postprocessing tuning (`tune.sh`, 2 checkpoints × 15 cases) | about 25 min of GPU, then 10–20 min of CPU |
| CPU inference per image, with TTA | one model: 1.5–3.5 min on a laptop CPU; the two-model submission: 5–8.5 min in Docker with 12 threads; `--no-tta` is about 4× faster |

## Testing

No test on the laptop trained anything (not a single optimiser step):

- All Python files compile and were checked for compatibility with Python 3.8, numpy 1.23 and torch 1.12. The syntax of every bash and PowerShell script was checked as well.
- Architecture: output shapes in training mode (deep supervision) and in inference mode are correct; loss and gradients are computed without updating the weights.
- NIfTI reorientation round trips (RAS, LPS, PLI, SRA) leave the data unchanged, and the output header is identical to the input.
- Preprocessing of 4 real cases, the patch sampler and the augmentation. The results were checked visually: liver and tumour contours lie exactly on the image.
- Export pipeline tested with random weights: `my_network_infer.py` ran from the Docker folder on im0 (78 s) and on the largest case, im47 with 512 × 512 × 136 voxels (194 s). Peak memory was about 1.4 GB (working set; 4.3 GB committed), far below the 32 GB limit. Spacing, origin and direction of the output are identical to the input when read with SimpleITK, as the evaluation script reads them.
- The organisers' metric script runs and returns all nine metrics.
- OOM handling was tested with simulated errors, because the laptop has no CUDA GPU. No weights were updated:
  - CUDA out-of-memory errors, cuBLAS/cuDNN allocation failures and exhausted CPU RAM are recognised as OOM; other CUDA errors are not.
  - Activation checkpointing gives loss and gradients identical to normal mode (relative difference 0), including at the first level of the network.
  - The order of the stages, the stop with exit code 3, the return to normal mode and the state saved in the checkpoint work as designed.
  - `train.py` ran from start to end on 4 small synthetic volumes with the optimiser step replaced by a no-op, and the final weights were checked to equal the initial ones. Training moved to micro-batch 1 after an OOM error, the new columns appeared in `training_log.csv`, and `--resume` kept the mode. Persistent OOM stopped with exit code 3 without losing finished epochs. Full-volume validation and the nine official metrics still ran afterwards.
  - Inference: the fallback path GPU → CPU accumulator → CPU model gives identical probabilities. Low-memory mode differs by at most 2.4e-4 in probability. Folder mode goes on with the other images after a corrupt file.
  - The output of `my_network_infer.py` on im0 and im47 is identical, voxel for voxel, to the output before the OOM changes, and the peak memory on im47 stays at about 1.4 GB.
- Not covered by the laptop tests: building the Docker image (Docker Desktop was not running), GPU training and `benchmark_gpu.py`, and a real OOM on the GPU. These run on the server.

After training:

- Both runs finished 200 epochs on Tesla K80 GPUs, resumed from `checkpoint_latest.pt` after each stop.
- `tune_postprocess.py` was first run on synthetic data: the fast postprocessing matched `atlas_seg/postprocess.py` on every case, a leaking checkpoint was refused and cached probabilities were reused. On the server, its default setting reproduced the full-volume validation of `train.py` exactly (tumour Dice 0.5404).
- The submitted container was built with Docker Desktop on Windows and run with `--network none --memory 32g`. Its output on training cases has the size, spacing, origin and direction of the input and contains only the labels 0, 1 and 2.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `no kernel image is available for execution on the device` | PyTorch without sm_37 kernels. Run `bash server/setup_env.sh` again, then `python check_env.py`. Do not upgrade torch. |
| `CUDA out of memory` in the log | Usually handled automatically (`[oom]` lines). See [Out-of-memory handling](#out-of-memory-handling). |
| Training stops with `[oom] STOP` (exit code 3) | Check `nvidia-smi`. If another process uses the GPU, run the same command again once it has ended. If the GPU is free, start a new run with another `EXP_DIR` and `--patch-size 48 160 160` or `--base-features 12`. |
| Epochs slower than usual, log shows `checkpointing` | Low-memory mode is active after an OOM error. Training returns to normal mode by itself after 10 epochs without OOM. |
| `[oom] ... retrying in low-memory mode` during inference | RAM is almost full; the image is processed again with float16 probability maps. Nothing to do if the output file is saved afterwards. |
| `GLIBC_2.xx not found` on import | The package was built for a newer Linux. Do not upgrade packages in `.venv`; keep the versions of `setup_env.sh`. |
| pip cannot download on the GPU node | The node has no Internet access. Run `setup_env.sh` on a login node that sees the same project folder, so that the GPU node can use the same `.venv`. If that `.venv` does not work on the GPU node, delete `.venv` and run `USE_MINIFORGE=1 bash server/setup_env.sh`. |
| Training stopped halfway | Run the same command again; training continues from `checkpoint_latest.pt`. |
| `checkpoint_latest.pt exists. Add --resume` | `train.py` was called directly, without `--resume`, on a folder that already holds a training run. |
| Low GPU utilisation in `nvidia-smi` | The CPU augmentation is the bottleneck; increase `--workers`. |
| `official metrics unavailable` | MedPy, SimpleITK or pandas is missing; Dice and tumour burden are still computed. |
| The server uses a job scheduler | Run `FOREGROUND=1 bash server/train.sh <fold> <gpu>` inside the job script. |
| `docker build` fails on the laptop | Make sure Docker Desktop is running and the Internet is reachable. Internet is only needed for the build; inference stays offline. |
| `docker build` fails on `typing_extensions` or `flit_core` | An older Dockerfile installed every package from the PyTorch index. The current one installs the dependencies from PyPI and only torch from the PyTorch CPU index, then runs `pip check`. |
| `SyntaxError: future feature annotations is not defined` | The system Python (3.6) ran instead of the one in `.venv`; on some servers `python` still points to it after activation. Call `.venv/bin/python` explicitly. |

Two more notes:

- Nothing trains on the laptop: `train.py` exits when no CUDA GPU is visible, and the scripts in `local\` only send or fetch files and test Docker inference.
- An upload sends only code (and the dataset zip). The folders `data/`, `experiments/`, `.venv/` and `submission/` on the server are never overwritten by an upload.

## License and citation

The code is released under the MIT license (see `LICENSE`). The ATLAS dataset and the organisers' example container are distributed by the challenge organisers under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and are not included here; `docker/check_pytorch.py` and the layout of `docker/` follow that example container.

If you use the dataset, please cite:

> Quinton, F.; Popoff, R.; Presles, B.; Leclerc, S.; Meriaudeau, F.; Nodari, G.; Lopez, O.; Pellegrinelli, J.; Chevallier, O.; Ginhac, D.; et al. A Tumour and Liver Automatic Segmentation (ATLAS) Dataset on Contrast-Enhanced Magnetic Resonance Imaging for Hepatocellular Carcinoma. *Data* **2023**, 8, 79. https://doi.org/10.3390/data8050079
