"""Validated local audio manifests and fixed-level dual-RIR scenes."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np
import torch


STRATIFIED = "speaker-stratified-80-10-10"
SPEAKER_DISJOINT = "speaker-disjoint-70-15-15"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_signal(path, sample_rate):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        signal = np.load(path, allow_pickle=False)
        if signal.dtype.kind != "f":
            raise ValueError(f"NPY must contain floating-point samples: {path}")
    elif path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != sample_rate:
                raise ValueError(f"WAV must be mono PCM16 at {sample_rate} Hz: {path}")
            signal = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64) / 32768
    else:
        raise ValueError(f"Supported formats are float NPY and mono PCM16 WAV: {path}")
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Expected nonempty finite mono samples: {path}")
    return signal.astype(np.float64, copy=False)


@dataclass(frozen=True)
class Scene:
    id: str
    target: torch.Tensor
    feedback_ir: torch.Tensor
    delay: int
    gain: float
    sample_rate: int


class Manifest:
    """Validate all splits and assets before selecting any training examples."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.hash = sha256(self.path)
        self.document = json.loads(self.path.read_text(encoding="utf-8"))
        doc = self.document
        if doc.get("schema_version") != 1 or doc.get("scope") not in ("synthetic_smoke", "real_data"):
            raise ValueError("Manifest needs schema_version=1 and an explicit scope.")
        if doc.get("level_policy") != "explicit_scales_no_normalization_no_clipping":
            raise ValueError("Specify the supported fixed-level policy.")
        policy = doc.get("speech_split_policy", "official")
        local_policies = (STRATIFIED, SPEAKER_DISJOINT)
        if policy not in ("official", *local_policies) or (
            policy in local_policies and doc["scope"] != "real_data"
        ):
            raise ValueError("Invalid speech split policy.")
        self.sample_rate = doc["sample_rate"]
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        self.entries = doc["entries"]
        if not self.entries:
            raise ValueError("Manifest is empty.")
        ids, ownership, asset_ids = set(), {}, {}
        checked_sources = set()
        for entry in self.entries:
            identity = entry["id"]
            if not isinstance(identity, str) or not identity or identity in ids:
                raise ValueError("Sample IDs must be nonempty and unique.")
            ids.add(identity)
            split = entry["split"]
            if split not in ("train", "validation", "test"):
                raise ValueError(f"Unknown split: {split}")
            fields = ["speaker_id", "room_id"]
            if policy in local_policies:
                fields += ["utterance_id", "source_sha256"]
                digest = entry.get("source_sha256", "")
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError(f"Missing or invalid source_sha256: {identity}")
            for field in fields:
                value = entry.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"Missing {field}: {identity}")
                if field == "speaker_id" and policy == STRATIFIED:
                    continue
                key = (field, value)
                if key in ownership and ownership[key] != split:
                    raise ValueError(f"Split leakage: {field}={value}")
                ownership[key] = split
            if type(entry["seed"]) is not int or type(entry["delay_samples"]) is not int or entry["delay_samples"] < 1:
                raise ValueError("seed/delay_samples must be integers, delay must be positive.")
            for field in ("gain", "dry_scale", "near_scale", "feedback_scale"):
                value = entry[field]
                if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{field} must be finite and positive.")
            for role in ("dry", "near_rir", "feedback_rir"):
                asset = entry[role]
                for field in ("id", "path", "sha256", "license", "provenance"):
                    if not isinstance(asset.get(field), str) or not asset[field].strip():
                        raise ValueError(f"Missing asset {field}: {identity}/{role}")
                if asset.get("sample_rate") != self.sample_rate:
                    raise ValueError(f"Sample-rate mismatch: {identity}/{role}")
                source = (self.path.parent / asset["path"]).resolve()
                actual_hash = sha256(source)
                if actual_hash != asset["sha256"]:
                    raise ValueError(f"Hash mismatch: {identity}/{role}")
                # Reject duplicate content across splits, even under different IDs.
                key = ("content", actual_hash)
                if key in ownership and ownership[key] != split:
                    raise ValueError(f"Split content leakage: {identity}/{role}")
                ownership[key] = split
                if asset["id"] in asset_ids and asset_ids[asset["id"]] != actual_hash:
                    raise ValueError(f"Conflicting asset ID: {asset['id']}")
                asset_ids[asset["id"]] = actual_hash
                if source not in checked_sources:
                    load_signal(source, self.sample_rate)
                    checked_sources.add(source)

    def scenes(self, split, *, dtype=torch.float32, device="cpu", limit=None):
        selected = [entry for entry in self.entries if entry["split"] == split]
        if limit is not None:
            selected = selected[:limit]
        return [self.load_scene(entry, dtype=dtype, device=device) for entry in selected]

    def load_scene(self, entry, *, dtype=torch.float32, device="cpu"):
        def signal(role):
            return load_signal((self.path.parent / entry[role]["path"]).resolve(), self.sample_rate)
        dry = signal("dry") * entry["dry_scale"]
        near = signal("near_rir") * entry["near_scale"]
        feedback = signal("feedback_rir") * entry["feedback_scale"]
        # Full near-end reverb is part of the supervised target, never truncated.
        target = np.convolve(dry, near, mode="full")
        if not np.isfinite(target).all() or not np.isfinite(feedback).all():
            raise ValueError(f"Non-finite scaled scene: {entry['id']}")
        return Scene(entry["id"], torch.tensor(target, dtype=dtype, device=device),
                     torch.tensor(feedback, dtype=dtype, device=device),
                     entry["delay_samples"], float(entry["gain"]), self.sample_rate)


def collate_scenes(scenes):
    if not scenes:
        raise ValueError("Empty batch.")
    if len({(s.delay, s.gain, s.sample_rate) for s in scenes}) != 1:
        raise ValueError("Group batches by delay/gain/sample_rate before collation.")
    lengths = torch.tensor([s.target.numel() for s in scenes], device=scenes[0].target.device)
    target = torch.nn.utils.rnn.pad_sequence([s.target for s in scenes], batch_first=True)
    rir = torch.nn.utils.rnn.pad_sequence([s.feedback_ir for s in scenes], batch_first=True)
    return target, rir, lengths
