"""Run one stage in a fresh interpreter, with one checkout on PYTHONPATH."""

import hashlib
import json
import sys
import time
from pathlib import Path

import flux_action
import numpy as np
import torch
from flux_action.models.text_encoder import load_text_encoder, text_contexts
from flux_action.models.video_vae import load_video_vae
from flux_action.policy import FluxActionPolicy

from summarize import TRIALS


class PrecomputedTextEncoder(torch.nn.Module):
    """Supply the same CPU embeddings to both revisions during warm-up."""

    def __init__(self, contexts):
        super().__init__()
        self.contexts = contexts
        self.calls = 0

    def forward_bucketed(self, text, *, fixed_length=None):
        context = self.contexts[text]
        if fixed_length is not None and context.size(1) != fixed_length:
            raise ValueError("The saved caption has a different token count")
        self.calls += 1
        return context


def read_inputs():
    path = samples / "observations.npz"
    meta = json.loads((samples / "inputs.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
    with np.load(path, allow_pickle=False) as data:
        assert data["episodes"].tolist() == [0, 1, 100, 110]
        assert data["frames"].tolist() == meta["frames"]
        cams, states, tasks = data["images"], data["states"], data["captions"].tolist()
    assert cams.shape == (4, 12, 3, 3, 360, 640) and cams.dtype == np.uint8
    assert (
        states.shape == (4, 12, 8)
        and states.dtype == np.float32
        and np.isfinite(states).all()
    )
    assert len(set(tasks)) == 4 and tasks == meta["captions"]
    return cams, states, tasks


def make_inputs(keys, device):
    cams, states, tasks = read_inputs()
    inputs = []
    # Cycle through all four episodes before moving to the next time point.
    for frame in range(12):
        for i, caption in enumerate(tasks):
            images = torch.from_numpy(cams[i, frame]).to(device)
            state = torch.from_numpy(states[i, frame]).to(device)
            inputs.append(
                dict(
                    task=caption,
                    state=state[None],
                    **dict(zip(keys, images[:, None].unbind(0), strict=True)),
                )
            )
    return inputs


@torch.no_grad()
def encode():
    captions = read_inputs()[2]
    device = torch.device("cuda:0")
    encoder = load_text_encoder(str(base / "text_encoder"), device)
    contexts = {s: text_contexts(encoder, [s], device)[0].cpu() for s in captions}
    print("Caption shapes", [tuple(v.shape) for v in contexts.values()])
    assert all(
        v.ndim == 3 and v.size(0) == 1 and v.numel() and v.isfinite().all()
        for v in contexts.values()
    )
    torch.save(contexts, text_path)


def load_policy(recipe, fmt):
    vae = load_video_vae(str(base / "video_vae.safetensors"), device="cuda")
    folder = recipe + ("-fp8r" if fmt == "fp8r" else "")
    policy = FluxActionPolicy.from_pretrained(
        str(droid / "variants" / folder),
        video_vae=vae,
        text_encoder=PrecomputedTextEncoder(
            torch.load(text_path, map_location="cpu", weights_only=True)
        ),
        device="cuda",
    )
    assert policy.config.num_inference_steps == {"sd": 1, "gd": 4}[recipe]
    assert policy.config.sampler == "cosmos_unipc"
    assert (policy.config.quantization == "fp8r") == (fmt == "fp8r")
    if not policy.prepare_inference(compile=True):
        raise RuntimeError("The policy did not enable compiled inference")
    inputs = make_inputs(policy.config.camera_order, policy.device)
    return policy, inputs


def finish_phase():
    # Keep resident weights and cached blocks. Only the peak counters start over.
    torch.cuda.synchronize()
    peaks = dict(
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    torch.cuda.reset_peak_memory_stats()
    return peaks


@torch.inference_mode()
def measure(recipe, fmt):
    policy, inputs = load_policy(recipe, fmt)

    def request(i, seed):
        policy.config.inference_seed = seed
        batch = inputs[i]
        start = time.perf_counter()
        values = policy.predict_action_chunk(batch).cpu()
        end = time.perf_counter()
        assert (
            values.shape == (1, 32, 8)
            and values.dtype == torch.float32
            and values.isfinite().all()
        )
        return (end - start) * 1000, values.numpy()[0].copy()

    memory = {"startup": finish_phase()}
    warm = [request(i, 7710 + i)[0] for i in range(10)]
    memory["compile_and_warmup"] = finish_phase()
    # Reject a run if a timed request needs to populate the text cache.
    warm_calls = policy.text_encoder.calls
    rows, outputs = [], []
    start = time.time()
    for i, seed in TRIALS:
        ms, commands = request(i, seed)
        rows.append((i, seed, ms))
        outputs.append(commands)
    end = time.time()
    memory["warm"] = finish_phase()
    if policy.text_encoder.calls != warm_calls:
        raise RuntimeError("Text cache miss during a timed request")
    result = dict(
        rows=rows,
        start=start,
        end=end,
        warm_ms=warm,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cudnn=torch.backends.cudnn.version(),
        peak_bytes=memory["warm"]["allocated"],
        memory_bytes=memory,
    )
    np.save("commands.npy", outputs, allow_pickle=False)
    Path("run.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    root, samples, base, droid, text_path = map(Path, sys.argv[1:6])
    if not __debug__:
        raise RuntimeError(
            "Run without Python optimization so that checks remain active"
        )
    source = Path(flux_action.__file__).resolve()
    assert source.is_relative_to(root / "src") and torch.cuda.device_count() == 1
    torch.manual_seed(127)
    if sys.argv[6] == "encode":
        encode()
    else:
        measure(*sys.argv[6:])
