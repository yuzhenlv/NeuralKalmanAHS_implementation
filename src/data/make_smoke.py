"""Generate a small, split-isolated synthetic fixture; not speech or measured RIR."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.manifest import sha256


def make_smoke(destination, seed=20261120, samples=6144, delay=2400, sample_rate=16000):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    entries = []
    for i, split in enumerate(("train", "train", "validation", "test")):
        rng = np.random.default_rng(seed + i)
        length = samples - i * 137
        if length <= delay + 256:
            raise ValueError("Fixture must include enough samples after feedback returns.")
        t = np.arange(length) / sample_rate
        # Slowly modulated harmonics plus independent noise, fixed physical scale.
        dry = sum(rng.uniform(0.01, 0.025) * np.sin(2*np.pi*f*t + rng.uniform(-np.pi, np.pi))
                  for f in (125 + 13*i, 310 + 17*i, 690 + 21*i))
        dry *= np.sin(np.pi * np.arange(length) / (length-1)) ** 2
        dry += rng.normal(0, 0.001, length)
        near = np.zeros(33 + 2*i)
        near[0], near[11+i], near[-1] = 0.9 + 0.02*i, 0.12, -0.04
        feedback = np.zeros(17 + i)
        feedback[0], feedback[5], feedback[-1] = 0.3 + 0.01*i, -0.07, 0.03
        entry = dict(id=f"synthetic-{i}", split=split, speaker_id=f"synthetic-speaker-{i}",
                     room_id=f"synthetic-room-{i}", seed=seed+i, gain=2.0, delay_samples=delay,
                     dry_scale=1.0, near_scale=1.0, feedback_scale=1.0)
        for role, array in (("dry", dry), ("near_rir", near), ("feedback_rir", feedback)):
            path = destination / f"{i}-{role}.npy"
            np.save(path, array.astype(np.float32), allow_pickle=False)
            entry[role] = dict(id=f"synthetic-{i}-{role}", path=path.name, sha256=sha256(path),
                               sample_rate=sample_rate, license="project-generated synthetic fixture",
                               provenance="src.data.make_smoke; analytic signal/sparse FIR, not measured")
        entries.append(entry)
    doc = dict(schema_version=1, scope="synthetic_smoke", sample_rate=sample_rate,
               level_policy="explicit_scales_no_normalization_no_clipping", entries=entries)
    path = destination / "manifest.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(make_smoke(args.output))
