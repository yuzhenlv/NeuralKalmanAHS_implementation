"""Build AISHELL-1 / RIR1201 manifests for the output-driven training loop.

From the repository root (NumPy, SciPy and the project's PyTorch environment):
    python -m src.data.synthesize prepare --output data/aishell1_speaker_disjoint_v1
    python -m src.data.synthesize epoch --dataset data/aishell1_speaker_disjoint_v1 --epoch 1
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import combinations
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
import wave

import numpy as np
import scipy
from scipy.io import loadmat
from scipy.signal import resample_poly, fftconvolve

from src.data.manifest import SPEAKER_DISJOINT, STRATIFIED, load_signal, sha256


RATE = 16000
RATE_IN = 48000
RT60_TAIL_SECONDS = 0.2
SPECTRUM_WINDOW = 128
SPECTRUM_HOP = 64
SPECTRUM_FRAME_STRIDE = 4
SPLITS = ("train", "validation", "test")
OFFICIAL = {"train": "train", "dev": "validation", "test": "test"}
PATHS = {"near_rir": "rir_human_to_mic", "feedback_rir": "rir_speaker_to_mic"}
ROOM_FIELDS = ("roomSize", "materialAbsorption", "materialScattering", "airTemperatureC",
               "relativeHumidity", "atmosphericPressurePa", "airAbsorption", "bandCenterFrequencies")
RT_BINS = ("0.05-0.15", "0.15-0.30", "0.30-0.45", "0.45-0.60")
ACTIVE_DBFS = -26.0
PEAK_LIMIT = 0.98
LICENSE = "User-provided copy; license not specified in local assets"


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def asset(root, path, identity, provenance):
    return dict(id=identity, path=path.relative_to(root).as_posix(), sha256=sha256(path),
                sample_rate=RATE, license=LICENSE, provenance=provenance)


def derived_seed(seed, *parts):
    payload = json.dumps([seed, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def signal_stats(h, rate):
    magnitude = np.abs(h)
    peak = float(magnitude.max())
    if peak == 0 or not np.isfinite(h).all():
        raise ValueError("empty-energy or non-finite IR")
    # First arrival is defined relative to each stage's peak (-40 dB).
    onset = int(np.argmax(magnitude >= 0.01 * peak))
    digest = hashlib.sha256(h.astype(h.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()
    return dict(samples=h.size, samples_sha256_le=digest, peak=peak, energy=float(np.sum(h.astype(np.float64)**2)),
                peak_sample=int(magnitude.argmax()), arrival_sample=onset, arrival_seconds=onset/rate)


def convert_ir(raw, rt60):
    if raw.ndim != 1 or not np.isrealobj(raw) or raw.size == 0:
        raise ValueError("expected a nonempty real IR vector")
    raw = raw.astype(np.float64)
    if not np.isfinite(raw).all() or not np.isfinite(rt60) or rt60 <= 0:
        raise ValueError("IR samples and RT60 must be finite; RT60 must be positive")
    magnitude = np.abs(raw)
    peak = magnitude.max()
    if peak == 0:
        raise ValueError("empty-energy IR")
    onset = int(np.argmax(magnitude >= 0.01 * peak))
    keep = min(raw.size, int(np.ceil((onset / RATE_IN + rt60 + RT60_TAIL_SECONDS) * RATE_IN)))
    cut = raw[:keep]
    h = (3 * resample_poly(cut, 1, 3, window=("kaiser", 5.0))).astype(np.float32)
    expected_size = (keep + 2) // 3
    if h.size != expected_size:
        raise ValueError("unexpected polyphase output length")
    original, truncated, converted = signal_stats(raw, RATE_IN), signal_stats(cut, RATE_IN), signal_stats(h, RATE)
    # Compare both sample rates on the same frequency grid. Ignore deep reference nulls.
    nfft = 3 * h.size
    band = np.fft.rfftfreq(h.size, 1/RATE)
    bins = np.flatnonzero((band >= 125) & (band <= 6000))
    reference = np.abs(np.fft.rfft(cut, nfft))[bins]
    passed = reference > reference.max() * 0.01
    if not passed.any():
        raise ValueError("no measurable reference passband")
    response = np.abs(np.fft.rfft(h.astype(np.float64), h.size))[bins]
    error = np.abs(20*np.log10(np.maximum(response[passed], 1e-300) / reference[passed]))
    qc = dict(original=original, truncated=truncated, converted=converted,
              retained_energy=truncated["energy"]/original["energy"],
              retained_samples=keep, retained_seconds=keep/RATE_IN,
              tail_after_rt60_seconds=keep/RATE_IN-onset/RATE_IN-rt60,
              passband_bins=int(passed.sum()), max_error_db=float(error.max()),
              worst_frequency_hz=float(band[bins[passed][error.argmax()]]),
              p95_error_db=float(np.percentile(error, 95)))
    return h, qc


def impulse_check():
    results = []
    for position in (900, 901, 902):
        pulse = np.zeros(RATE_IN)
        pulse[position] = 1
        h, _ = convert_ir(pulse, 0.05)
        peak = int(np.abs(h).argmax())
        if abs(peak - position/3) > 1:
            raise ValueError(f"IR impulse check failed at 48 kHz sample {position}")
        results.append(dict(input_peak_sample=position, output_peak_sample=peak))
    tail = np.zeros(RATE_IN)
    tail[900], tail[4096] = 1, 2
    h, qc = convert_ir(tail, 0.05)
    tail_peak = int(np.abs(h).argmax())
    if abs(tail_peak - 4096/3) > 1 or qc["retained_samples"] <= 4096:
        raise ValueError("IR impulse check failed to preserve the late reflection")
    results.append(dict(input_peak_sample=4096, output_peak_sample=tail_peak))
    return results


def read_ir(root, mat_path):
    meta = json.loads(mat_path.with_suffix(".mat.json").read_text(encoding="utf-8"))
    digest = sha256(mat_path)
    if digest != meta["sha256"] or meta["file"] != mat_path.name:
        raise ValueError("MAT filename or SHA-256 disagrees with sidecar")
    mat = loadmat(mat_path, simplify_cells=True)
    if mat["fs"] != 48000:
        raise ValueError(f"expected 48 kHz, got {mat['fs']}")
    generator = mat["cfg"]["generatorSHA256"]
    if meta.get("generatorSHA256", generator) != generator:
        raise ValueError("generator hash disagrees with MAT cfg")
    room = {key: np.asarray(mat[key], dtype=np.float64).tolist() for key in ROOM_FIELDS}
    key = hashlib.sha256(json.dumps(room, sort_keys=True, allow_nan=False).encode()).hexdigest()
    rt = float(mat["targetRT60"])
    if not 0.05 <= rt <= 0.60:
        raise ValueError(f"RT60 outside protocol bins: {rt}")
    row = dict(id=mat_path.stem, file=mat_path.name, sha256=digest, original_split=meta["split"],
               room_id=key, generator=generator, target_rt60=rt, original_qa={k: meta[k] for k in ("human", "speaker")},
               rt_bin=RT_BINS[np.searchsorted([0.15, 0.30, 0.45], rt, side="right")],
               distance_band=int(mat["humanDistanceBand"]), distance_m=float(mat["humanMicDistance"]))
    row["qc"] = {}
    for role, field in PATHS.items():
        samples, qc = convert_ir(mat[field], rt)
        path = root / "ir" / f"{mat_path.stem}-{role}.npy"
        np.save(path, samples, allow_pickle=False)
        row[role] = asset(root, path, path.stem, f"RIR1201/{mat_path.name}#{field}")
        row["qc"][role] = qc
    return row


def split_rooms(rows, seed):
    rooms = defaultdict(list)
    for row in rows:
        rooms[row["room_id"]].append(row)
    rng = np.random.default_rng(derived_seed(seed, "rooms"))
    groups = list(rooms.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    holdout = len(rows)//10
    quotas = np.array([len(rows)-2*holdout, holdout, holdout])
    fractions = quotas / len(rows)
    used = np.zeros(3, dtype=int)
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for group in groups:
        strata = Counter((r["rt_bin"], r["distance_band"], r["generator"]) for r in group)
        # Largest stratum deficits get the next room, subject to the exact split totals.
        scores = sum(n * (fractions*(counts[key].sum()+n) - counts[key]) for key, n in strata.items())
        fits = used + len(group) <= quotas
        if not fits.any():
            raise ValueError("room groups cannot be placed by this allocation at the requested split sizes")
        choices = np.flatnonzero(fits & (scores == scores[fits].max()))
        idx = int(rng.choice(choices))
        used[idx] += len(group)
        for key, n in strata.items():
            counts[key][idx] += n
        for row in group:
            row["split"] = SPLITS[idx]


def ir_inventory(root, source, seed):
    mats = sorted(source.glob("*.mat"))
    sidecars = {p.name[:-5] for p in source.glob("*.mat.json")}
    if not mats or {p.name for p in mats} != sidecars:
        missing = sorted({p.name for p in mats} ^ sidecars)
        raise ValueError(f"expected paired MAT and MAT.JSON in {source}; unmatched: {missing}")
    (root / "ir").mkdir()
    rows, errors = [], []
    for path in mats:
        try:
            rows.append(read_ir(root, path))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise ValueError("IR asset errors:\n" + "\n".join(errors))
    split_rooms(rows, seed)
    # The manifest loader enforces this on selected scenes. Check the whole pool now.
    seen = {}
    for row in rows:
        for role in PATHS:
            digest = row[role]["sha256"]
            if seen.setdefault(digest, row["split"]) != row["split"]:
                raise ValueError(f"IR content crosses splits: {row['file']} / {role}")
    return rows


def speech_files(source):
    """Read one file at a time. Never extract an archive member by its supplied path."""
    for path in sorted(source.rglob("*.wav")):
        name = path.relative_to(source).as_posix()
        yield PurePosixPath(name), name, path.read_bytes()
    for path in sorted(source.rglob("*.tar.gz")):
        with tarfile.open(path, mode="r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith(".wav"):
                    name = PurePosixPath(member.name)
                    with archive.extractfile(member) as stream:
                        yield name, f"{path.relative_to(source).as_posix()}!{name}", stream.read()


def active_rms(samples):
    # 20 ms nonoverlapping frames, final frame measured over its actual sample count.
    starts = np.arange(0, len(samples), 320)
    sizes = np.diff(np.append(starts, len(samples)))
    energies = np.add.reduceat(np.square(samples), starts)
    power = energies / sizes
    active = power >= 0.01 * power.max()  # -20 dB relative to the strongest frame RMS
    return float(np.sqrt(energies[active].sum() / sizes[active].sum()))


def speech_inventory(root, source, seed):
    rows, identities, speakers, contents = [], {}, {}, {}
    (root / "speech").mkdir()
    for name, origin, data in speech_files(source):
        if len(name.parts) < 3 or name.parts[-3] not in OFFICIAL:
            raise ValueError(f"expected train/dev/test / speaker / utterance.wav: {origin}")
        split, speaker = OFFICIAL[name.parts[-3]], name.parts[-2]
        uid = name.stem
        if speakers.setdefault(speaker, split) != split:
            raise ValueError(f"speaker appears in multiple splits: {speaker}")
        digest = hashlib.sha256(data).hexdigest()
        identity = (split, speaker, digest)
        if uid in identities:
            if identities[uid] != identity:
                raise ValueError(f"conflicting copies of utterance {uid}: {origin}")
            continue  # An archive and its already unpacked WAV may coexist.
        identities[uid] = identity
        if contents.setdefault(digest, split) != split:
            raise ValueError(f"source audio crosses splits: {origin}")
        with wave.open(io.BytesIO(data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError(f"expected mono PCM16 at 16 kHz: {origin}")
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
        if len(pcm) != frames*2:
            raise ValueError(f"truncated WAV: {origin}")
        row = dict(id=uid, speaker_id=speaker, split=split, source=origin, sha256=digest, samples=frames)
        rows.append(row)
        if frames < 3*RATE:
            row["excluded"] = "shorter_than_3s"
            continue
        length = min(frames, 6*RATE)
        rng = np.random.default_rng(derived_seed(seed, "crop", uid))
        start = int(rng.integers(frames-length+1))
        pcm = pcm[2*start:2*(start+length)]
        rms = active_rms(np.frombuffer(pcm, dtype="<i2").astype(np.float64)/32768)
        if rms == 0:
            row["excluded"] = "silent_crop"
            continue
        path = root / "speech" / f"{uid}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, RATE, length, "NONE", "not compressed"))
            wav.writeframes(pcm)
        dry = asset(root, path, f"dry-{uid}", f"AISHELL-1/{origin} [{start}:{start+length}]")
        if contents.setdefault(dry["sha256"], split) != split:
            raise ValueError(f"cropped audio crosses splits: {origin}")
        row.update(start=start, length=length, active_rms=rms, dry=dry)
    return sorted(rows, key=lambda r: r["id"])


def shuffled_cycles(items, rng):
    """Visit every item once before reuse, with a new order on each pass."""
    while True:
        for i in rng.permutation(len(items)):
            yield items[i]


def stratify_utterances(rows, seed):
    by_speaker = defaultdict(list)
    for row in rows:
        row["official_split"] = row["split"]
        row["split"] = None
        group = by_speaker[row["speaker_id"]]
        if "dry" in row:
            group.append(row)
    total = 0
    extra_to_validation = True
    owners = {}
    for speaker, population in sorted(by_speaker.items()):
        ordered = sorted(population, key=lambda r: (derived_seed(seed, "split", speaker, r["id"]), r["id"]))
        n = len(ordered)
        if n < 3:
            raise ValueError(f"{speaker} has only {n} eligible utterances for three nonempty splits")
        # Round cumulative 20% to avoid systematic per-speaker rounding drift.
        held = min(n-1, max(2, (total+n+2)//5 - (total+2)//5))
        validation = held//2 + int(held % 2 and extra_to_validation)
        if held % 2:
            extra_to_validation = not extra_to_validation
        total += n
        for split, subset in zip(SPLITS, (ordered[held:], ordered[:validation], ordered[validation:held])):
            for row in subset:
                for digest in (row["sha256"], row["dry"]["sha256"]):
                    if owners.setdefault(digest, split) != split:
                        raise ValueError(f"duplicate recording in different splits: {row['id']}")
                row["split"] = split


def split_speakers(rows, seed):
    by_speaker = defaultdict(list)
    for row in rows:
        row["official_split"] = row["split"]
        row["split"] = None
        by_speaker[row["speaker_id"]].append(row)
    counts = {speaker: sum("dry" in row for row in group)
              for speaker, group in by_speaker.items()}
    speakers = sorted(s for s, count in counts.items() if count)
    if len(speakers) < 3:
        raise ValueError(f"speaker-independent split needs at least 3 eligible speakers; found {len(speakers)}")
    eval_count = min(max(1, round(0.15 * len(speakers))), (len(speakers) - 1) // 2)
    total = sum(counts.values())
    target = np.array([0.70, 0.15, 0.15])

    def score(train, validation, test):
        sizes = np.array([sum(counts[s] for s in group) for group in (train, validation, test)])
        proportions = sizes / total
        return float(np.square((proportions-target)/target).sum())

    if len(speakers) <= 16:
        best = None
        for validation in combinations(speakers, eval_count):
            remaining = tuple(s for s in speakers if s not in validation)
            for test in combinations(remaining, eval_count):
                held = set(validation) | set(test)
                train = tuple(s for s in speakers if s not in held)
                tie_break = derived_seed(seed, "speaker-split", train, validation, test)
                candidate = (score(train, validation, test), tie_break, train, validation, test)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
        assignment = {s: "train" for s in best[2]}
        assignment.update({s: "validation" for s in best[3]})
        assignment.update({s: "test" for s in best[4]})
    else:
        # Largest speakers are assigned first to the split furthest below its utterance quota.
        capacities = np.array([len(speakers)-2*eval_count, eval_count, eval_count])
        quotas = target * total
        allocated = np.zeros(3)
        speaker_counts = np.zeros(3, dtype=int)
        tie_order = {s: derived_seed(seed, "speaker-order", s) for s in speakers}
        ordered = sorted(speakers, key=lambda s: (-counts[s], tie_order[s]))
        assignment = {}
        for speaker in ordered:
            possible = np.flatnonzero(speaker_counts < capacities)
            split_index = min(possible, key=lambda i: (allocated[i]/quotas[i],
                                                        derived_seed(seed, speaker, int(i))))
            assignment[speaker] = SPLITS[split_index]
            allocated[split_index] += counts[speaker]
            speaker_counts[split_index] += 1
    for speaker, group in by_speaker.items():
        split = assignment.get(speaker)
        for row in group:
            row["split"] = split
    if set(assignment.values()) != set(SPLITS):
        raise ValueError("speaker split failed to populate all three partitions")


def pairs(speech, irs, split, rng, all_utterances=False):
    if split == "train":
        for i in rng.permutation(len(speech)):
            yield speech[i], irs[rng.integers(len(irs))]
        return
    if all_utterances:
        rooms = shuffled_cycles(irs, rng)
        for i in rng.permutation(len(speech)):
            yield speech[i], next(rooms)
        return
    by_speaker = defaultdict(list)
    for utterance in speech:
        by_speaker[utterance["speaker_id"]].append(utterance)
    speakers = shuffled_cycles(sorted(by_speaker), rng)
    utterances = {k: shuffled_cycles(v, rng) for k, v in by_speaker.items()}
    rooms = shuffled_cycles(irs, rng)
    count = 1000 if split == "validation" else 200
    if count < len(irs):
        raise ValueError(f"{count} {split} scenes cannot cover {len(irs)} IRs")
    for _ in range(count):
        yield next(utterances[next(speakers)]), next(rooms)


def target_spectrum_p95(target):
    if target.size < SPECTRUM_WINDOW:
        raise ValueError("target is too short to fit a spectrum scale")
    window = np.sqrt(0.5 - 0.5*np.cos(2*np.pi*np.arange(SPECTRUM_WINDOW)/SPECTRUM_WINDOW))
    frame_stride = SPECTRUM_HOP * SPECTRUM_FRAME_STRIDE
    frames = np.lib.stride_tricks.sliding_window_view(target, SPECTRUM_WINDOW)[::frame_stride]
    spectrum = np.fft.rfft(frames * window, axis=1)
    return float(np.percentile(np.abs(spectrum), 95))


def scene_entries(root, speech, irs, split, seed, epoch, target_dir=None, *,
                  all_utterances=False, spectrum_quantiles=None):
    pool = [r for r in speech if r["split"] == split and "dry" in r]
    if not pool:
        return
    paths = [r for r in irs if r["split"] == split]
    if not paths:
        raise ValueError(f"no IRs allocated to {split}")
    split_seed = derived_seed(seed, split, epoch if split == "train" else 0)
    rng = np.random.default_rng(split_seed)
    for i, (voice, ir) in enumerate(pairs(pool, paths, split, rng, all_utterances)):
        scene_seed = derived_seed(split_seed, i)
        scene_rng = np.random.default_rng(scene_seed)
        near = load_signal(root / ir["near_rir"]["path"], RATE)
        dry = load_signal(root / voice["dry"]["path"], RATE)
        target = fftconvolve(dry, near, mode="full")
        peak = float(np.max(np.abs(target)))
        scale = 10**(ACTIVE_DBFS/20) / voice["active_rms"]
        if peak*scale > PEAK_LIMIT:
            scale = PEAK_LIMIT / peak
        scaled_target = target * scale
        if split == "train" and spectrum_quantiles is not None:
            spectrum_quantiles.append(target_spectrum_p95(scaled_target))
        base = f"train-e{epoch:04}-{i:06}" if split == "train" else f"{split}-{i:06}"
        entry = dict(base_id=base, split=split, speaker_id=voice["speaker_id"], room_id=ir["room_id"],
                     ir_id=ir["id"], seed=scene_seed, delay_samples=int(scene_rng.integers(2400, 4001)),
                     dry=voice["dry"], near_rir=ir["near_rir"], feedback_rir=ir["feedback_rir"],
                     dry_scale=scale, near_scale=1.0, feedback_scale=1.0, target_samples=len(target),
                     target_peak=peak*scale, active_dry_dbfs=20*np.log10(scale*voice["active_rms"]))
        if "official_split" in voice:
            entry.update(utterance_id=voice["id"], source_sha256=voice["sha256"])
        if target_dir is not None:
            path = target_dir / f"{base}.npy"
            np.save(path, scaled_target.astype(np.float32), allow_pickle=False)
            entry["target_cache"] = asset(root, path, f"target-{base}", "full scaled dry * near_rir")
        if split == "test":
            for gain in (2.0, 2.5, 3.0):
                yield dict(entry, id=f"{base}-g{gain:g}", gain=gain)
        else:
            yield dict(entry, id=base, gain=float(scene_rng.uniform(1, 3)))


def manifest(entries, epoch, policy="official"):
    doc = dict(schema_version=1, scope="real_data", sample_rate=RATE, train_epoch=epoch,
               level_policy="explicit_scales_no_normalization_no_clipping", entries=entries)
    if policy != "official":
        doc["speech_split_policy"] = policy
    return doc


def quality_report(irs, speech, entries):
    report = {}
    for split in SPLITS:
        voices = [r for r in speech if r["split"] == split]
        paths = [r for r in irs if r["split"] == split]
        qc = {}
        for band in RT_BINS:
            for role in PATHS:
                records = [r["qc"][role] for r in paths if r["rt_bin"] == band]
                if records:
                    ratios = [q["retained_energy"] for q in records]
                    qc[f"{band}/{role}"] = dict(count=len(records), min=min(ratios), mean=float(np.mean(ratios)),
                                                max=max(ratios), above_0_1_db=sum(q["max_error_db"] > 0.1 for q in records))
        report[split] = dict(ir_pairs=len(paths), rooms=len({r["room_id"] for r in paths}),
                             speakers=len({r["speaker_id"] for r in voices}), utterances=len(voices),
                             source_hours=sum(r["samples"] for r in voices)/RATE/3600,
                             eligible=sum("dry" in r for r in voices),
                             exclusions=dict(Counter(r["excluded"] for r in voices if "excluded" in r)),
                             scenes=sum(e["split"] == split for e in entries), retention_by_rt60_and_path=qc)
    return report


def prepare(root, ir_root, speech_root, seed, save_targets, policy=SPEAKER_DISJOINT):
    impulse_results = impulse_check()
    irs = ir_inventory(root, ir_root, seed)
    speech = speech_inventory(root, speech_root, seed)
    if not any("dry" in r for r in speech):
        raise ValueError(f"no eligible 3–6 s clips in {speech_root}")
    local = policy in (STRATIFIED, SPEAKER_DISJOINT)
    if policy == STRATIFIED:
        stratify_utterances(speech, seed)
        with (root/"utterance-splits.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ("id", "speaker_id", "official_split", "split", "sha256", "source", "samples", "excluded"), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(speech)
    elif policy == SPEAKER_DISJOINT:
        split_speakers(speech, seed)
        with (root/"speaker-splits.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ("id", "speaker_id", "official_split", "split", "sha256", "source", "samples", "excluded"), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(speech)
    for split in SPLITS:
        if not any(r["split"] == split and "dry" in r for r in speech):
            print(f"{split}: no eligible official speech; generating 0 scenes", file=sys.stderr)
    config = dict(seed=seed, speech_split_policy=policy, ir_source=str(ir_root.resolve()), speech_source=str(speech_root.resolve()),
                  scipy=scipy.__version__, numpy=np.__version__, sample_rate=RATE,
                  ir_processing="48 kHz: truncate after 1% peak onset + target RT60 + 0.2 s, then 3 * resample_poly(1, 3, Kaiser beta=5)",
                  ir_qc="125–6000 Hz, exclude bins <= -40 dB of passband maximum; compare on a shared grid with the RT60-truncated IR",
                  arrival="first sample >= 1% of peak", active_rms="20 ms frames within 20 dB of loudest frame RMS",
                  active_dbfs=ACTIVE_DBFS, target_peak_limit=PEAK_LIMIT, dry_clip=">=3 s; seeded 6 s crop if longer",
                  acoustic_observation_samples=2*RATE, wola_delay_samples=64,
                  target="full linear convolution; observation and WOLA drain excluded from target")
    target_dir = root/"targets" if save_targets else None
    if target_dir is not None:
        target_dir.mkdir()
    spectrum_quantiles = []
    entries = [e for split in SPLITS for e in scene_entries(
        root, speech, irs, split, seed, 0, target_dir, all_utterances=local,
        spectrum_quantiles=spectrum_quantiles,
    )]
    if not spectrum_quantiles or not np.isfinite(spectrum_quantiles).all() or min(spectrum_quantiles) <= 0:
        raise ValueError("could not fit a finite positive training-only spectrum scale")
    config.update(spectrum_normalization="global_train_median_utterance_p95",
                  spectrum_scale=float(np.median(spectrum_quantiles)),
                  spectrum_scale_utterances=len(spectrum_quantiles),
                  spectrum_scale_window=SPECTRUM_WINDOW, spectrum_scale_hop=SPECTRUM_HOP,
                  spectrum_scale_frame_stride=SPECTRUM_FRAME_STRIDE)
    write_json(root/"assets.json", dict(config=config, irs=irs, speech=speech))
    write_json(root/"manifest.json", manifest(entries, 0, policy))
    report = quality_report(irs, speech, entries)
    if local:
        fixed = [e for split in ("validation", "test") for e in scene_entries(root, speech, irs, split, seed, 0)]
        for e in fixed:
            e["id"] = "fixed-" + e["id"]
            e["base_id"] = "fixed-" + e["base_id"]
        write_json(root/"fixed-evaluation.json", manifest(fixed, 0, policy))
        report["speech_partition"] = dict(policy=policy, seed=seed, raw=len(speech),
            exclusions=dict(Counter(r["excluded"] for r in speech if "excluded" in r)),
            by_speaker={s: dict(Counter(r["split"] for r in speech if r["speaker_id"] == s and r["split"]))
                        for s in sorted({r["speaker_id"] for r in speech})})
    write_json(root/"quality.json", dict(report, impulse_check=impulse_results))
    return {k: report[k]["scenes"] for k in SPLITS}


def build_dataset(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"choose a new version directory: {output}")
    for source in (args.ir_root.resolve(), args.speech_root.resolve()):
        if not source.is_dir() or source in output.parents:
            raise ValueError(f"expected an existing source directory separate from the output: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ahs-prepare-") as tmp:
        root = Path(tmp)/"dataset"
        root.mkdir()
        counts = prepare(root, args.ir_root, args.speech_root, args.seed, args.save_targets, args.speech_split_policy)
        root.rename(output)
    print(f"{output/'manifest.json'}  {counts}")


def new_epoch(root, epoch):
    if epoch < 1:
        raise ValueError("use epoch >= 1; manifest.json contains epoch 0")
    dest = root / f"manifest-epoch-{epoch:04}.json"
    if dest.exists():
        raise FileExistsError(dest)
    inventory = json.loads((root/"assets.json").read_text(encoding="utf-8"))
    fixed = json.loads((root/"manifest.json").read_text(encoding="utf-8"))["entries"]
    entries = list(scene_entries(root, inventory["speech"], inventory["irs"], "train",
                                 inventory["config"]["seed"], epoch))
    if not entries:
        raise ValueError("this dataset has no training pool")
    entries.extend(row for row in fixed if row["split"] != "train")
    with tempfile.TemporaryDirectory(dir=root, prefix=".ahs-epoch-") as tmp:
        staging = Path(tmp)/dest.name
        write_json(staging, manifest(entries, epoch, inventory["config"].get("speech_split_policy", "official")))
        os.link(staging, dest)  # Atomic publication also rejects concurrent writers of the same epoch.
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="index actual assets and synthesize epoch 0 and fixed evaluation scenes")
    build.add_argument("--ir-root", type=Path, default=Path("data/RIR1201"))
    build.add_argument("--speech-root", type=Path, default=Path("data/data_aishell1"))
    build.add_argument("--output", type=Path, required=True, help="new version directory")
    build.add_argument("--seed", type=int, default=20261201)
    build.add_argument("--speech-split-policy", choices=("official", STRATIFIED, SPEAKER_DISJOINT),
                       default=SPEAKER_DISJOINT,
                       help="official partitions, per-speaker utterance split, or speaker-disjoint 70/15/15")
    build.add_argument("--save-targets", action="store_true", help="also cache the full float32 near-end targets")
    sample = commands.add_parser("epoch", help="resample training scenes, reusing prepared clips and fixed evaluation")
    sample.add_argument("--dataset", type=Path, required=True)
    sample.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        build_dataset(args)
    else:
        new_epoch(args.dataset, args.epoch)


if __name__ == "__main__":
    main()
