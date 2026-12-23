# FLUX Action inference benchmarks

Compare warm inference latency, GPU memory use, and robot commands between two revisions of [FLUX Action](https://github.com/black-forest-labs/flux-action). One command runs both revisions on the same NVIDIA GPU with the same observations and seeds.

The benchmark covers **compiled DROID inference** with the single-step (SD) and four-step (GD) policies in BF16 or FP8r. Each request starts with three camera images and the robot state on the GPU. It ends when the CPU receives 32 commands with eight values each. Timing includes image encoding and sampling. It excludes video decoding, text encoding, network transport, model loading, compilation, and warm-up.

## Set up the environment

Use Linux x86-64, Python 3.12, Git, uv, FFmpeg, and one visible NVIDIA GPU with a driver compatible with CUDA 12.8. The GPU must support the model and precision you select. Check that `nvidia-smi` reports a single GPU. Run the commands below from this repository.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements.txt
uv pip check
```

Set `BASE_TREE` and `HEAD_TREE` to two clean FLUX Action checkouts at different commits. Both must support the selected DROID variant and the same inference interface. The benchmark imports Python code from each checkout. Use revisions you trust. Keep data and output directories outside both checkouts.

```sh
export BASE_TREE=/path/to/baseline
export HEAD_TREE=/path/to/candidate
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
```

## Prepare inputs once

Use an account with access to [Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID), the [DROID filter](https://huggingface.co/KarlP/droid), [FLUX Action Base](https://huggingface.co/black-forest-labs/flux-3-action-base), and [FLUX Action DROID](https://huggingface.co/black-forest-labs/flux-3-action-droid). Follow the access terms for each source. Run `hf auth login` on the download machine if needed.

The example below downloads just the files for SD FP8r. Change `MODEL` or `PRECISION` before downloading another variant. If the files are already available, reuse the cache and prepared observations.

```sh
export MODEL=sd           # sd or gd
export PRECISION=fp8r     # bf16 or fp8r
export DROID_SOURCE="$PWD/data/droid"
uv pip install pyarrow==21.0.0
python - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from bench import BASE, DROID

lock = json.loads((Path(os.environ["BASE_TREE"]) / "configs/droid/public_sample.lock.json").read_text())
source = os.environ["DROID_SOURCE"]
hf_hub_download(lock["filter_repo_id"], lock["filter_file"], revision=lock["filter_revision"], local_dir=source)
files = [name for name in lock["files"] if name.startswith("success/")]
for camera, index in [("exterior_image_1_left", 3), ("exterior_image_2_left", 3), ("wrist_image_left", 1)]:
    files.append(f"success/videos/observation.image.{camera}/chunk-000/file-{index:03d}.mp4")
snapshot_download(lock["dataset_id"], repo_type="dataset", revision=lock["dataset_revision"],
                  allow_patterns=files, local_dir=source)
variant = os.environ["MODEL"] + ("-fp8r" if os.environ["PRECISION"] == "fp8r" else "")
snapshot_download("black-forest-labs/flux-3-action-base", revision=BASE,
                  allow_patterns=["text_encoder/*", "video_vae.safetensors"])
snapshot_download("black-forest-labs/flux-3-action-droid", revision=DROID,
                  allow_patterns=[f"variants/{variant}/*"])
PY
python prepare_inputs.py "$BASE_TREE" "$DROID_SOURCE" ./observations
```

The preparation script checks file hashes and extracts 12 observations from each of four episodes. It uses the baseline checkout's sample lock plus three additional video hashes in [prepare_inputs.py](prepare_inputs.py). If those three videos are in another directory, pass its root with `--extra`. Use the same prepared files for both revisions. Only the preparation machine needs PyArrow and FFmpeg.

## Run a comparison

The runner uses local snapshots and runs offline. Choose a new output directory for each comparison.

```sh
python bench.py --base "$BASE_TREE" --head "$HEAD_TREE" \
  --inputs ./observations --hub "$HF_HUB_CACHE" \
  --model "$MODEL" --precision "$PRECISION" --output ./results
```

The baseline text encoder computes the four caption embeddings once in a separate process. Each worker supplies these embeddings through the policy's text encoder interface. The policy fills its own cache during warm-up. A cache miss during timing invalidates the run. This design excludes changes to the text encoder from the comparison.

The runner starts four fresh processes in the order **baseline → candidate → candidate → baseline** (A1, B1, B2, A2). Each uses separate compilation caches, 10 warm-up requests, and 96 timed requests. The runner checks the commit and GPU identity before each process. Running the baseline first and last helps reveal changes in performance over time.

## Interpret the results

| File | Contents |
|---|---|
| `summary.json` | Median latency, paired changes, uncertainty, drift, p95 latency, memory, and command comparisons |
| `pairs.json` | Baseline and candidate timing for each observation and seed |
| `metadata.json`, `packages.txt` | Commits, model revisions, input checksum, GPU, driver, power limit, and software versions |
| `A1/`, `B1/`, `B2/`, `A2/` | Individual timings and warm-ups, GPU samples, and command arrays |

**Latency.** Negative changes mean lower latency. Each of the 48 observations has two seeds. For each of the 96 inputs, the runner averages the two timings for each revision and computes the change relative to the baseline average. The median paired change can differ from the difference between the displayed medians.

**Uncertainty.** The 95% bootstrap intervals use 10,000 resamples of the 48 observations. Each resample keeps both seeds and all four runs together. Frames from the same recording can be correlated. The intervals describe variation across these inputs on this host. They do not measure variation across hosts or builds.

**Drift.** Check both run orders and the difference between A1 and A2. The summary marks a comparison as inconclusive if the direction changes with order or baseline choice, baseline drift matches or exceeds the measured change, or the percentage interval includes zero.

**Commands.** For all six pairs of runs, `different_requests` counts requests with any bitwise difference. `command_mae` gives the mean absolute difference across all 24,576 command values per pair. Compare A1–A2 and B1–B2 with the four cross-revision pairs. Independent builds can produce different commands. This check does not measure robot task success.

**Memory.** The runner records peak PyTorch allocated and reserved memory separately during startup, compilation and warm-up, and timed inference. Each phase compares the higher of the two peaks for each revision in MiB. The separate text encoding process is excluded. Device samples every 200 ms include CUDA overhead and other GPU users and can miss brief peaks.

Keep recordings, prepared observations, embeddings, commands, and weights private.

## Check the runner

Run the tests without a GPU or model weights. The text encoder test uses the FLUX Action checkout on the Python path.

```sh
uv pip install pytest
env PYTHONPATH="$BASE_TREE/src" python -m pytest -q
```

To regenerate a summary from a completed comparison, run `python summarize.py ./results`. This replaces the summary and paired timing files in that directory.
