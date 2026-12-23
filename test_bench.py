"""Exercise the launcher with a simulated GPU and known timings."""

import json
import subprocess as sp
from argparse import Namespace

import numpy as np
import pytest

import bench
from summarize import ORDER, TRIALS, summarize


def test_launch(tmp_path, monkeypatch):
    cfg = Namespace(
        base=tmp_path / "base",
        head=tmp_path / "head",
        inputs=tmp_path,
        output=tmp_path / "results",
        hub=tmp_path,
        model="sd",
        precision="fp8r",
    )
    for path in [
        "inputs.json",
        "observations.npz",
        f"models--black-forest-labs--flux-3-action-base/snapshots/{bench.BASE}/video_vae.safetensors",
        f"models--black-forest-labs--flux-3-action-base/snapshots/{bench.BASE}/text_encoder",
        f"models--black-forest-labs--flux-3-action-droid/snapshots/{bench.DROID}/variants/sd-fp8r/model.safetensors",
    ]:
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"sha256":"test"}')
    calls = []

    class Monitor:
        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self):
            pass

    def simulate(cmd, *, env, cwd, check):
        calls.append((cwd.name, env["PYTHONPATH"], env["TORCHINDUCTOR_CACHE_DIR"]))
        if cwd.name == "encode":
            return
        ms = {"A1": 100, "B1": 90, "B2": 92, "A2": 102}[cwd.name]
        peak = {"A1": 100, "B1": 105, "B2": 101, "A2": 102}[cwd.name]
        memory = {
            phase: dict(allocated=(peak + offset) * 2**20, reserved=200 * 2**20)
            for phase, offset in (
                ("startup", 30),
                ("compile_and_warmup", 10),
                ("warm", 0),
            )
        }
        (cwd / "gpu.csv").write_text(
            f"time,temp,clock,memory.used [MiB],power\nt,50,1800, {peak + 200} MiB,100\nt,50,1800, 210 MiB,100\n"
        )
        (cwd / "run.json").write_text(
            json.dumps(dict(memory_bytes=memory, rows=[[i, s, ms] for i, s in TRIALS]))
        )
        arr = np.zeros((96, 32, 8), np.float32)
        if cwd.name == "B2":
            arr[0, 0, 0] = -0.0
        if cwd.name == "B1":
            arr[0, 0, 0] = 1.0
        np.save(cwd / "commands.npy", arr)

    specs = "RTX 5090, 580.95.05, 575.00 W"
    monkeypatch.setattr(sp, "check_output", lambda *a, **kw: f"GPU-test, {specs}\n")
    monkeypatch.setattr(bench, "read_commit", lambda root: root.name)
    monkeypatch.setattr(sp, "Popen", Monitor)
    monkeypatch.setattr(sp, "run", simulate)
    bench.run(cfg)
    metadata = json.loads((cfg.output / "metadata.json").read_text())
    assert metadata["gpu"] == specs
    assert [tag for tag, _, _ in calls] == ["encode", *ORDER]
    assert [p for _, p, _ in calls] == [
        str(getattr(cfg, k) / "src") for k in ("base", "base", "head", "head", "base")
    ]
    assert len({c for _, _, c in calls}) == 5
    result = json.loads((cfg.output / "summary.json").read_text())
    assert result["change_pct"] == pytest.approx(-1000 / 101)
    assert result["interval_ms"] == [-10, -10] and not result["inconclusive"]
    assert result["different_requests"]["A1-B2"] == 1
    assert result["different_requests"]["A1-A2"] == 0
    assert len(result["command_mae"]) == 6
    assert result["command_mae"]["A1-B1"] == pytest.approx(1 / (96 * 32 * 8))
    # A sign bit differs for positive and negative zero, but their distance is zero.
    assert result["command_mae"]["A1-B2"] == 0
    memory = result["peak_MiB"]
    assert memory["warm"]["allocated"]["change"] == 3
    assert memory["warm"]["reserved"]["change"] == 0
    assert memory["startup"]["allocated"]["original"] == 132
    assert memory["compile_and_warmup"]["allocated"]["changed"] == 115
    assert memory["sampled_device_full_run"]["changed"] == 305
    (cfg.output / "B2/gpu.csv").write_text("t,52,1800,[N/A],100\n")
    assert "change" not in summarize(cfg.output)["peak_MiB"]["sampled_device_full_run"]
    p = cfg.output / "B1/run.json"
    data = json.loads(p.read_text())
    for row in data["rows"]:
        row[2] = 104
    p.write_text(json.dumps(data))
    assert summarize(cfg.output)["inconclusive"]
    data["rows"].reverse()
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seeds"):
        summarize(cfg.output)


def test_precomputed_text_encoder():
    import torch
    from flux_action.models.text_encoder import text_contexts
    from worker import PrecomputedTextEncoder

    contexts = {"pick": torch.ones(1, 3, 8), "place": torch.zeros(1, 3, 8)}
    encoder = PrecomputedTextEncoder(contexts)
    captions = ["place", "pick", "place"]
    values = text_contexts(encoder, captions, "cpu")
    for caption, value in zip(captions, values, strict=True):
        assert torch.equal(value, contexts[caption].bfloat16())
    assert encoder.calls == len(captions)
    with pytest.raises(KeyError):
        text_contexts(encoder, ["unknown"], "cpu")
    with pytest.raises(ValueError):
        text_contexts(encoder, ["pick"], "cpu", fixed_length=5)
