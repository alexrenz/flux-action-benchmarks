"""Compare two FLUX Action revisions on a single GPU."""

import argparse
import json
import os
import subprocess as sp
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path

from summarize import ORDER, summarize

HERE = Path(__file__).resolve().parent
BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
DROID = "7305ef6d95de95ca4100c2e117c23ce580307335"


def read_commit(repo):
    def git(*args):
        return sp.check_output(["git", "-C", repo, *args], text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError(f"Use a clean checkout: {repo}")
    return git("rev-parse", "HEAD")


def read_gpu():
    fields = "uuid,name,driver_version,power.limit"
    info = sp.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader"], text=True
    ).splitlines()
    if len(info) != 1:
        raise ValueError("Expose exactly one GPU")
    return info[0].split(", ", 1)


def run(args):
    trees = {"A": args.base, "B": args.head}
    commits = {k: read_commit(v) for k, v in trees.items()}
    if commits["A"] == commits["B"]:
        raise ValueError("Checkouts have the same commit")

    def snapshot(name, rev):
        return (
            args.hub
            / ("models--black-forest-labs--flux-3-action-" + name)
            / "snapshots"
            / rev
        )

    base, droid = snapshot("base", BASE), snapshot("droid", DROID)
    variant = args.model + ("-fp8r" if args.precision == "fp8r" else "")
    for path in [
        base / "video_vae.safetensors",
        base / "text_encoder",
        droid / "variants" / variant / "model.safetensors",
        args.inputs / "observations.npz",
        args.inputs / "inputs.json",
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    out = args.output
    # Use the UUID to detect a device change, but save only the GPU specifications.
    uuid, gpu = read_gpu()
    out.mkdir(parents=True)
    metadata = dict(
        commits=commits,
        gpu=gpu,
        model=args.model,
        precision=args.precision,
        base=BASE,
        droid=DROID,
        python=sys.version,
        inputs=json.loads((args.inputs / "inputs.json").read_text())["sha256"],
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    for name in ("bench.py", "worker.py", "summarize.py"):
        (out / name).write_bytes((HERE / name).read_bytes())
    packages = sorted(f"{d.name}=={d.version}" for d in distributions())
    (out / "packages.txt").write_text("\n".join(packages) + "\n")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        text = Path(tmp) / "text.pt"
        for tag in ("encode", *ORDER):
            key = "A" if tag == "encode" else tag[0]
            root = trees[key]
            if read_gpu() != [uuid, gpu] or read_commit(root) != commits[key]:
                raise RuntimeError("Device or source changed")
            print(tag, commits[key], flush=True)
            folder = out / tag
            folder.mkdir()
            env = dict(
                os.environ,
                PYTHONPATH=str(root / "src"),
                HF_HUB_OFFLINE="1",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="4",
                MKL_NUM_THREADS="4",
                TORCHINDUCTOR_COMPILE_THREADS="4",
            )
            for name in (
                "TORCHINDUCTOR_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "CUDA_CACHE_PATH",
            ):
                env[name] = str(Path(tmp) / tag / name)
            params = ["encode"] if tag == "encode" else [args.model, args.precision]
            cmd = [
                sys.executable,
                HERE / "worker.py",
                root,
                args.inputs,
                base,
                droid,
                text,
                *params,
            ]
            with (folder / "gpu.csv").open("w") as log:
                monitor = sp.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,power.draw",
                        "--format=csv",
                        "-lms",
                        "200",
                    ],
                    stdout=log,
                )
                try:
                    sp.run(cmd, env=env, cwd=folder, check=True)
                    if monitor.poll() is not None:
                        raise RuntimeError("GPU monitoring stopped")
                finally:
                    monitor.terminate()
                    monitor.wait()
    print(json.dumps(summarize(out), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["base", "head", "inputs", "hub", "output"]:
        parser.add_argument(
            "--" + name, type=lambda s: Path(s).resolve(), required=True
        )
    parser.add_argument("--model", choices=["sd", "gd"], required=True)
    parser.add_argument("--precision", choices=["bf16", "fp8r"], required=True)
    run(parser.parse_args())
