"""Extract the benchmark observations from the DROID recordings."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--extra", type=Path)
args = parser.parse_args()
SOURCE = args.source
CACHE = args.extra or SOURCE
LOCK = json.loads((args.repo / "configs/droid/public_sample.lock.json").read_text())
EXTRA = {
    "success/videos/observation.image.exterior_image_1_left/chunk-000/file-003.mp4": "19b3c8a406d6837250f6d7aa3bd3b46ecffdd37ee7d17aa26ecbde2c1975bced",
    "success/videos/observation.image.exterior_image_2_left/chunk-000/file-003.mp4": "352d7479576359eabb04d38fce92996cae1bc79d46a40a4361abe6b782ebf2d6",
    "success/videos/observation.image.wrist_image_left/chunk-000/file-001.mp4": "6cec11933eaf0903bc83c60a9ef2cab43054b4a29484ccd3886a993811944ea1",
}
EPISODES = (0, 1, 100, 110)
CAMERAS = ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left")


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(name):
    path = (CACHE if name in EXTRA else SOURCE) / name
    assert hash_file(path) == (EXTRA | LOCK["files"])[name], name
    return path


def decode(video, frames):
    # Use frame numbers from the start of the source file, as in the repository converter.
    expr = "+".join(f"eq(n\\,{n})" for n in frames)
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "3",
            "-i",
            str(video),
            "-vf",
            "select=" + expr,
            "-frames:v",
            str(len(frames)),
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    return (
        np.frombuffer(data, np.uint8)
        .reshape(len(frames), 360, 640, 3)
        .transpose(0, 3, 1, 2)
    )


def main():
    ranges = json.loads(verify(LOCK["filter_file"]).read_text())
    filters = [("episode_index", "in", list(EPISODES))]
    records = pq.read_table(
        verify("success/meta/episodes/chunk-000/file-000.parquet"), filters=filters
    )
    rows = pq.read_table(
        verify("success/data/chunk-000/file-000.parquet"), filters=filters
    )
    assert sorted(records["episode_index"].to_pylist()) == list(EPISODES)
    frames, states, tasks = [], [], []
    sources = {}
    for ep in EPISODES:
        (item,) = [r for r in records.to_pylist() if r["episode_index"] == ep]
        base = "gs://xembodiment_data/r2d2/r2d2-data-full/" + item["episode_id"].strip(
            "/"
        )
        lo, hi = ranges[f"{base}/recordings/MP4--{base}/trajectory.h5"][0]
        assert (
            hi - lo >= 45 and item["data/file_index"] == item["data/chunk_index"] == 0
        )
        take = np.linspace(lo, hi - 33, 12, dtype=int)
        part = rows.filter(rows["episode_index"].to_numpy() == ep)
        np.testing.assert_array_equal(
            part["frame_index"].to_numpy(), np.arange(item["length"])
        )
        np.testing.assert_array_equal(
            part["index"].to_numpy(),
            np.arange(item["dataset_from_index"], item["dataset_to_index"]),
        )
        assert len(set(part["task_index"].to_pylist())) == 1
        joints = np.asarray(
            part["observation.state.joint_positions"].to_pylist(), np.float32
        )
        grip = np.asarray(
            part["observation.state.gripper_position"].to_pylist(), np.float32
        )
        states.append(np.column_stack((joints, grip.reshape(-1)))[take])
        tasks.append(item["tasks"][0].split(" | ")[0])
        frames.append(take)
        for cam in CAMERAS:
            key = "videos/observation.image." + cam
            start, end = [
                item[key + "/" + s + "_timestamp"] * 15 for s in ("from", "to")
            ]
            assert max(abs(start - round(start)), abs(end - round(end))) < 2e-5
            assert (
                round(end) - round(start) == item["length"]
                and item[key + "/chunk_index"] == 0
            )
            name = f"success/{key}/chunk-000/file-{item[key + '/file_index']:03d}.mp4"
            sources.setdefault(name, []).append(
                (len(tasks) - 1, CAMERAS.index(cam), take + round(start))
            )
    images = np.empty((4, 12, 3, 3, 360, 640), np.uint8)
    for name, entries in sources.items():
        indexes = np.concatenate([r[2] for r in entries])
        assert (np.diff(indexes) > 0).all()
        print(name, len(indexes), flush=True)
        for (i, c, _), data in zip(
            entries, np.split(decode(verify(name), indexes), len(entries)), strict=True
        ):
            images[i, :, c] = data
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "observations.npz"
    np.savez_compressed(
        path,
        images=images,
        states=states,
        captions=tasks,
        frames=frames,
        episodes=EPISODES,
    )
    meta = dict(
        sha256=hash_file(path),
        revision=LOCK["dataset_revision"],
        extra=EXTRA,
        episodes=EPISODES,
        captions=tasks,
        frames=np.stack(frames).tolist(),
        bytes=path.stat().st_size,
    )
    (args.output / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(tasks, meta["bytes"])


if __name__ == "__main__":
    main()
