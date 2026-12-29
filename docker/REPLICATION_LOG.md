---
venue: IROS
year: 2025
repo: meng152634__CA2Point
url: https://github.com/meng152634/CA2Point
commit: b6fc173
paper: "CA2Point: Learning Keypoint Detection and Description with Context Aggregation and Cross Augmentation"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/ (run_demo.py, light_run.py, eval_hpatches.py, summarize_hpatches.py, fetch_weights.py)
base_image: python:3.10-slim-bookworm (PyTorch 2.1.2 cu118)
gpu_required: optional
data: "2 HPatches pairs bundled; weights 55 MB from Git LFS; HPatches sequences 1.28 GB downloaded for the evaluation"
demo: runs demo.ipynb unmodified, headless and offline, and compares its figures with the stored ones
run_command: "docker build -t osrr/meng152634__ca2point:demo . && docker run --rm --init osrr/meng152634__ca2point:demo"
result: partial
result_detail: "demo.ipynb reproduced exactly (142 and 111 matches, figures identical); HPatches at 480: homography accuracy 0.555/0.869 at 1/3 px (paper 0.571/0.896), MMA 0.468/0.760 over all matches, 0.484/0.791 co-visible only (paper 0.503/0.809)"
fixes: "weights are an LFS pointer (fetched with checksum); 31 % denormal weights flushed to zero (CPU 20 times faster or more); unused maps freed to fit in 6 GB; dependencies of torch taken from PyPI"
image_size: 5.3 GB
build_minutes: 14
work_minutes: 135
date: "2026-12-29"
---

## Summary
The released network with the released weights reproduces the notebook to the pixel. On HPatches, with the paper's setting (shorter side 480, threshold 0.85, mutual nearest neighbours), homography accuracy is within 0.03 of Table I. MMA is within 0.03 when only co-visible keypoints are matched, but 0.035 to 0.049 lower over all keypoints. My criterion asked for the second, so the result is `partial`, although the difference is probably one of definition. The claims against other learned methods were not tested, except ALIKED, which is not in the paper's table.

**No licence:** the repository has none, so the image must not be published.

## Repository
Inference code only (network, extractor, matcher, plots, one notebook); no training or evaluation code. Only the "Full" model is released (13.8 M values); the paper's "Tiny" model is not. The paper is closed at IEEE; a PDF is on the authors' group page (https://meridiancas.github.io/publications/pdffiles/Meng-IROS2025-CA2Point.pdf) and gives Table I.

## Steps
1. Criterion written before the first run (`criterion.txt`), not changed.
2. Weights from the public LFS endpoint: SHA-256 correct, loads with `weights_only=True`. The pointer in the clone is untouched.
3. First build failed: the PyTorch index now offers source packages that need `flit_core`. Dependencies are installed from PyPI first.
4. First demo: `DeadKernelError`, killed at the 6 GB limit after 12 minutes. Two causes: 4,295,959 of 13,775,457 weights are denormal numbers (a 160x160 image takes 32.6 s, 1.6 s with `torch.set_flush_denormal(True)`, same output), and the forward pass keeps full-resolution maps it no longer needs. `docker/light_run.py` flushes the denormals and frees the maps through hooks; keypoints, descriptors and scores are bit-identical (tested on v_boat). The notebook gets it through an IPython startup file.
5. HPatches evaluation (`docker/eval_hpatches.py`, mine). It reads descriptors only at the keypoints; equal to the authors' `extract()` in 12 of 12 images tested.
6. Native-size runs stopped twice for GPU memory. The largest images ran in half precision (on v_boat: 2006 of 2016 keypoints the same); `v_posters` did not fit even so and is left out for CA2Point.

## Result
```
[demo] figure 0..3: pixels that differ by > 10: 0.0000%
[demo] i_autannes: keypoints 671 / 1180, mutual nearest neighbours 382, kept by the ground-truth filter (3 px) 142, stored figure 142
[demo] v_boat: keypoints 2016 / 1192, mutual nearest neighbours 537, kept by the ground-truth filter (3 px) 111, stored figure 111
[check] image matched with itself, 2016 correct matches: matcher returns 0
[demo] RESULT: PASS
```
**HPatches, shorter side 480, 116 sequences (580 pairs)**, all keypoints of each method. HEA = homography accuracy (mean corner error), at 1/3 px; AUC of the same error; "co-vis." = only keypoints visible in both images. The paper does not say which sequences it used; with the usual 108, CA2Point gives HEA 0.556/0.869 and MMA 0.468/0.765.

| Method | keypoints | HEA 1/3 | AUC 1/3 | MMA 1/3 | MMA co-vis. 1/3 | Rep. 1/3 |
|---|---|---|---|---|---|---|
| Paper, Ours-F + MNN | 1028 | 0.571/0.896 | 0.293/0.614 | 0.503/0.809 | | 0.376/0.636 |
| CA2Point, released code | 1052 | 0.555/0.869 | 0.285/0.595 | 0.468/0.760 | 0.484/0.791 | 0.371/0.645 |
| CA2Point, coordinates corrected | 1052 | 0.560/0.878 | 0.299/0.610 | 0.472/0.767 | 0.489/0.799 | 0.372/0.645 |
| ALIKED-N16 | 1270 | 0.562/0.876 | 0.287/0.613 | 0.554/0.812 | 0.564/0.830 | 0.421/0.656 |
| RootSIFT | 2154 | 0.605/0.864 | 0.354/0.635 | 0.429/0.567 | 0.454/0.601 | 0.313/0.525 |
| ORB | 4055 | 0.400/0.722 | 0.205/0.472 | 0.291/0.517 | 0.297/0.530 | 0.443/0.741 |

- Paired differences, bootstrap over sequences (95 %): CA2Point has lower HEA@1 than RootSIFT (-0.050 [-0.095, -0.005]) and equal HEA@3; it equals ALIKED in HEA and is lower in MMA@3 (-0.052 [-0.069, -0.036]). The paper has no SIFT row. With at most 2048 keypoints the values hardly change.
- **Native size, 108 sequences:** MMA at 1 to 10 px for CA2Point (535 pairs): 0.372 0.587 0.690 0.737 0.763 0.778 0.788 0.794 0.800 0.804; HEA 1/3/5: 0.411/0.764/0.864. RootSIFT: MMA@3 0.514, HEA@3 0.770. ORB: 0.491, 0.633.
- **Check of my evaluation:** ALIKED-N16, native, 108 sequences: MMA@3 74.6 %, HEA@3 77.6 %; its paper (arXiv 2304.03608, Table IV) gives 74.43 % and 77.22 %.
- **Time (information):** 383 ms per 640x480 image on the Quadro P3000, 10.3 s on two CPU threads with denormals flushed (load about 2).

| Criterion | Outcome |
|---|---|
| C1 notebook | met, exact |
| C2 HPatches within 0.03, keypoints within 10 % | HEA and keypoints met; MMA@1 (-0.035) and MMA@3 (-0.049) not met over all keypoints, met for co-visible ones |
| C3 evaluation code | met |

## How to reproduce
From `git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/meng152634__CA2Point.git` and `cd meng152634__CA2Point` (if the fork exists; there is no licence), use the run command above: about 3.5 minutes on 2 cores, 6 GB of RAM. For HPatches, download `hpatches-sequences-release.zip` (huggingface.co/datasets/vbalnt/hpatches) to `<data>`, clone cvg/LightGlue (5a650c4), put `aliked-n16.pth` in `<torch home>/hub/checkpoints` and follow the command in `CLAUDE.md`.

## Limitations / notes
- **Descriptors read at the wrong place:** `extract()` rescales the keypoints to the original size, truncates them to integers, and then uses these coordinates in the descriptor map of the resized image. The error is at most about 5 px and, by arithmetic, never out of range for normal sizes; it is zero when both sides are multiples of 8 (444 of the 648 native images are not). Both images of a pair often have the same shift, so the loss is small at 480. At native size with viewpoint change the correction (descriptor at the detected pixel, no truncation) raises HEA@1 from 0.222 to 0.316 and MMA@1 from 0.271 to 0.312. For illumination, where both images truncate alike, it lowers MMA@1 (0.479 to 0.444).
- **The matcher uses the ground truth:** `MNNMatcher.match` removes all matches with more than 3 px of error, so the README figures show only correct ones (142 of 382 and 111 of 537). When none is wrong, `[:-0]` returns an empty list (tested).
- RANSAC settings (3 px, 10,000 iterations) and image interpolation are mine; the paper does not give them. Pose estimation, visual localization, odometry and the "top-10k" rows were not tested.
- Review (main session): MMA, co-visible MMA and homography accuracy recomputed from the saved keypoints and matches with a separate script: identical to three decimals for CA2Point, corrected CA2Point, ALIKED and RootSIFT at 480, and for CA2Point, corrected CA2Point and ALIKED at native size (viewpoint HEA@1 0.222 and 0.316 included). Native ground truth equals the HPatches files; at 480 another pixel-centre convention for the rescaled homographies changes no value by more than 0.004. The descriptor indexing and the `[:-error_num]` slice are confirmed in the source. The label stays `partial` because the criterion, fixed before the first run, asked for the MMA over all keypoints.
