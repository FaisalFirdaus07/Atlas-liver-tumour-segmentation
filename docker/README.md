# ATLAS liver and tumour segmentation: CPU Docker container

Region-based 3D U-Net (whole liver and tumour) trained on the 60 ATLAS training
CE-MRI volumes. Inference runs on the CPU only and needs no Internet access.

## Files

| File | Role |
| --- | --- |
| `Dockerfile`, `requirements.txt` | CPU image: Python 3.10, PyTorch 2.5.1 (CPU build), NumPy, SciPy, NiBabel |
| `my_network_infer.py` | inference script (command line of the challenge) |
| `my_network.pt` | trained weights and configuration (one model, or several for an ensemble) |
| `unet.py` | network definition (implemented in `atlas_seg/network.py`) |
| `my_network_train.py` | how the network was trained; prints the configuration stored in `my_network.pt` |
| `check_pytorch.py` | quick PyTorch check |
| `atlas_seg/` | preprocessing, network, sliding-window inference and postprocessing |
| `MRIImages/` | mount point for the images |

## Build

```bash
docker build -t atlas_seg .
docker run --rm atlas_seg python3 check_pytorch.py
```

## Run

```bash
docker run -v /absolute/path/to/MRIImages:/app/MRIImages -it atlas_seg
# inside the container, in /app:
python3 my_network_infer.py -i MRIImages/im0.nii.gz -o MRIImages/output_network_image.nii.gz -s my_network.pt
```

Non-interactive run on a whole folder (each `*.nii.gz` is segmented, same file names):

```bash
docker run --rm --network none --memory 32g \
  -v /absolute/path/to/MRIImages:/app/MRIImages \
  -v /absolute/path/to/Predictions:/app/Predictions \
  atlas_seg python3 my_network_infer.py -i MRIImages -o Predictions -s my_network.pt
```

Output: `uint8` label map with 0 = background, 1 = liver, 2 = tumour, written on the
voxel grid (shape, affine and header) of the input image.

Options: `--no-tta` (about 4x faster, slightly less accurate), `--threads N`, `-v` (verbose).

Memory: the peak is about 1.4 GB of RAM on the largest training image (512 x 512 x 136).
After an out-of-memory error an image is processed once more in low-memory mode
(float16 probability maps). In folder mode a failing image does not stop the
others; at the end the script lists the failed files and exits with code 1.

## Method in short

1. Reorientation to LPS, crop to the non-zero field of view, per-image z-score
   normalisation (non-zero voxels, clipped to the 0.5 to 99.5 percentiles),
   resampling to 3.0 x 1.0 x 1.0 mm (z, y, x).
2. Sliding-window inference (50 % overlap, Gaussian weighting) with mirroring
   test-time augmentation; sigmoid outputs for the whole liver and the tumour.
3. Probabilities resampled back to the input grid, thresholded at 0.5; largest
   connected liver component kept; tumour restricted to the liver; if no voxel
   passes the tumour threshold, the most probable tumour component is kept
   (every ATLAS patient has at least one tumour).
