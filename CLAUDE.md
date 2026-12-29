# CLAUDE.md

CA2Point (IROS 2025): keypoint detector and descriptor (VGG backbone + FPN, global context by LGCA transformers, keypoint/descriptor cross augmentation PDCA). Inference only: no training or evaluation code upstream. The repository has no licence.

## Run
- `docker build -t osrr/meng152634__ca2point:demo .` (fetches `weights/model-49.pt`, a Git LFS file, and checks its SHA-256)
- `docker run --rm --init osrr/meng152634__ca2point:demo`: runs `demo.ipynb` unmodified on the CPU, offline, and compares its figures with the stored ones (about 3 min with 2 cores, 6 GB of RAM). `-e DEMO_OUT=<dir>` keeps the figures.
- HPatches (download `hpatches-sequences-release.zip`, 1.28 GB), with a GPU; needs a clone of cvg/LightGlue in PYTHONPATH and the ALIKED-N16 weights in `$TORCH_HOME/hub/checkpoints`:
  `docker run --rm --init --gpus all -v <data>:/hp:ro -v <LightGlue>:/lg:ro -v <torch home>:/hub:ro -v <out>:/out -e TORCH_HOME=/hub -e PYTHONPATH=/opt/CA2Point:/opt/CA2Point/docker:/lg osrr/meng152634__ca2point:demo python docker/eval_hpatches.py /hp/hpatches-sequences-release /out 480`, then `python docker/summarize_hpatches.py /out/480`.

## Architecture
- `ca2point/extractor.py` `CA2PointExtractor.extract(rgb uint8)` -> keypoints (int), descriptors (128, scaled by a reliability weight), scores; threshold 0.85, NMS radius 4. Loads `weights/model-49.pt` from the current directory; the default device is the CPU.
- `ca2point/network.py` (model), `lgca/` (global context on a 32x32 grid), `pdca/` (KED, DEK), `matcher.py` (mutual NN + filter with the ground-truth homography, for figures only), `visual.py`.
- `docker/`: `run_demo.py`, `light_run.py` (flushes denormal weights, frees unused maps), `eval_hpatches.py`, `summarize_hpatches.py`, `fetch_weights.py`.

## Known problems of the released code (not edited)
- `extract` reads descriptors at the rescaled coordinates in the map of the resized image (sizes not multiple of 8).
- `MNNMatcher.match` returns no match when all matches are correct (`[:-0]`), and removes wrong matches with the ground truth.
- 31 % of the weights are denormal numbers: very slow on a CPU unless `torch.set_flush_denormal(True)`.
