"""Combine independent ABBA runs. The unit of resampling is one observation."""

import csv
import json
from pathlib import Path

import numpy as np

ORDER = ("A1", "B1", "B2", "A2")
TRIALS = [(i % 48, 112300 + i) for i in range(96)]


def read_device_peak(path):
    # The monitor samples the whole device and can miss brief peaks.
    with path.open() as stream:
        samples = []
        for row in csv.reader(stream):
            if len(row) == 5:
                value = row[3].strip().removesuffix(" MiB")
                if value.isdigit():
                    samples.append(int(value))
    return max(samples, default=None)


def summarize_memory(root, runs):
    def compare(values):
        a, b, c, d = values
        result = dict(runs=dict(zip(ORDER, values, strict=True)))
        if None not in values:
            original, changed = max(a, d), max(b, c)
            result.update(original=original, changed=changed, change=changed - original)
        return result

    memory = {}
    for phase in ("startup", "compile_and_warmup", "warm"):
        memory[phase] = {
            key: compare([run["memory_bytes"][phase][key] / 2**20 for run in runs])
            for key in ("allocated", "reserved")
        }
    memory["sampled_device_full_run"] = compare(
        [read_device_peak(root / tag / "gpu.csv") for tag in ORDER]
    )
    return memory


def summarize(root):
    runs = [json.loads((root / tag / "run.json").read_text()) for tag in ORDER]
    for run in runs:
        if [(i, s) for i, s, t in run["rows"]] != TRIALS:
            raise ValueError("Unexpected observations or seeds")
    a, b, c, d = times = np.array([[t for _, _, t in r["rows"]] for r in runs])
    if not (np.isfinite(times) & (times > 0)).all():
        raise ValueError("Invalid timings")
    original, changed = (a + d) / 2, (b + c) / 2
    delta = changed - original
    pct = 100 * delta / original
    # Each seed occupies one group of 48 rows. Draw both rows for an observation together.
    draws = np.random.default_rng(42).integers(48, size=(10000, 48))

    def interval(x):
        medians = np.median(x[np.hstack((draws, draws + 48))], axis=1)
        return np.percentile(medians, [2.5, 97.5]).tolist()

    first, second, drift = [
        np.median(100 * (y - x) / x) for x, y in [(a, b), (d, c), (a, d)]
    ]
    vs_a1, vs_a2 = [np.median(100 * (changed - x) / x) for x in (a, d)]
    lo, hi = interval(pct)
    result = dict(
        original_ms=np.median(original),
        changed_ms=np.median(changed),
        change_ms=np.median(delta),
        change_pct=np.median(pct),
        interval_ms=interval(delta),
        interval_pct=[lo, hi],
        first_pct=first,
        second_pct=second,
        baseline_drift_pct=drift,
        vs_A1_pct=vs_a1,
        vs_A2_pct=vs_a2,
        inconclusive=bool(
            first * second <= 0
            or vs_a1 * vs_a2 <= 0
            or abs(np.median(pct)) <= abs(drift)
            or lo <= 0 <= hi
        ),
        pooled_p95_ms=[np.percentile(x, 95) for x in ([a, d], [b, c])],
    )
    result["peak_MiB"] = summarize_memory(root, runs)
    commands = {
        tag: np.load(root / tag / "commands.npy", allow_pickle=False) for tag in ORDER
    }
    for x in commands.values():
        if x.shape != (96, 32, 8) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid commands")
    result["different_requests"] = {}
    result["command_mae"] = {}
    for i, left in enumerate(ORDER):
        for right in ORDER[i + 1 :]:
            pair = f"{left}-{right}"
            x, y = commands[left], commands[right]
            mismatch = x.view(np.int32) != y.view(np.int32)
            result["different_requests"][pair] = int(mismatch.any(axis=(1, 2)).sum())
            result["command_mae"][pair] = float(np.abs(x.astype(np.float64) - y).mean())
    pairs = [
        dict(
            observation=i,
            seed=s,
            original_ms=x,
            changed_ms=y,
            change_ms=z,
            change_pct=p,
        )
        for (i, s), x, y, z, p in zip(
            TRIALS, original, changed, delta, pct, strict=True
        )
    ]
    (root / "pairs.json").write_text(json.dumps(pairs, indent=2))
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
