"""Train NeuralKalmanAHS over complete epochs of a prepared real-speech dataset."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

from src.optimization import guard_gradients, coverage_row, coverage_summary, audio_quality
from src.selection import selection_key
from src.curriculum import parse_gains, next_stage, TrainingGain, update_stage_monitor

from src.data.manifest import SPEAKER_DISJOINT, Manifest, sha256
from src.data.synthesize import new_epoch
from src.models.processor import Processor, ProcessorConfig
from src.train import environment, restore_checkpoint, save_checkpoint, write_json
from src.training import branch_gradients, run_batch


@dataclass(frozen=True)
class DetectorConfig:
    """Engineering thresholds, shared by training and validation (not paper settings)."""
    window_ms: float = 20.0
    growth_db: float = 1.0
    growth_steps: int = 3
    min_rms: float = 1.0

    def __post_init__(self):
        for name in ("window_ms", "growth_db", "min_rms"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"detector {name} must be finite and positive")
        if type(self.growth_steps) is not int or self.growth_steps < 1:
            raise ValueError("detector growth_steps must be a positive integer")


class HowlingDetected(Exception):
    def __init__(self, sample, reason="amplitude", metrics=None):
        self.sample = sample
        self.reason = reason
        self.metrics = metrics or {}
        description = ("100 consecutive microphone samples above full scale" if reason == "amplitude"
                       else "sustained microphone RMS growth")
        super().__init__(f"{description} at sample {sample}")


class MicrophoneDetector:
    """Track a single sentence, including runs that span a hop boundary."""
    def __init__(self, sample_rate=16000, config=None):
        self.config = config or DetectorConfig()
        if type(sample_rate) is not int or sample_rate < 1:
            raise ValueError("sample_rate must be a positive integer")
        self.window = max(1, round(sample_rate*self.config.window_ms/1000))
        self.trailing = 0
        self.pending = np.empty(0, dtype=np.float64)
        self.previous_rms = 0.0
        self.growing = 0
        self.position = 0

    def __call__(self, start, block):
        if start != self.position or block.ndim != 2 or block.shape[0] != 1 or not block.shape[1]:
            raise ValueError("detector requires contiguous, nonempty single-sentence blocks starting at zero")
        samples = block[0].detach().cpu().double().numpy()
        if not np.isfinite(samples).all():
            raise FloatingPointError(f"non-finite microphone at hop starting at {start}")
        above = np.abs(samples) > 1
        starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
        ends = np.flatnonzero(above & ~np.r_[above[1:], False]) + 1
        if starts.size and starts[0] == 0:
            starts[0] -= self.trailing
        hits = starts[ends-starts >= 100]
        event = HowlingDetected(start + int(hits[0]) + 99) if hits.size else None
        self.trailing = int(ends[-1]-starts[-1]) if above[-1] else 0
        # Fixed sample windows, independent of callback/hop boundaries. Only
        # completed windows are inspected; the event is their final sample.
        joined = np.concatenate((self.pending, samples))
        window_start = start - len(self.pending)
        consumed = 0
        while consumed + self.window <= len(joined):
            values = joined[consumed:consumed+self.window]
            peak = float(np.abs(values).max())
            rms = peak * float(np.sqrt(np.mean((values/peak)**2))) if peak else 0.0
            rise = (20*(math.log10(rms)-math.log10(self.previous_rms))
                    if rms > 0 and self.previous_rms > 0 else None)
            self.growing = self.growing+1 if rise is not None and rise >= self.config.growth_db else 0
            self.previous_rms = rms
            consumed += self.window
            if self.growing >= self.config.growth_steps and rms > self.config.min_rms:
                sample = window_start + consumed - 1
                if event is None or sample < event.sample:
                    event = HowlingDetected(sample, "energy_growth", dict(rms=rms, growth_db=rise,
                                            growth_steps=self.growing, window_samples=self.window))
                break
        self.pending = joined[consumed:].copy()
        self.position += len(samples)
        if event is not None:
            raise event


def minimum_training_samples(config, hop, delay):
    """First complete loss window reachable by every enabled branch.

    Q[0] -> P[2] -> W[3] -> E[3], requiring 4H samples. For actual
    playback, R first becomes available in frame floor(D/H)+1 (WOLA adds H),
    and its weight update reaches E one frame later. Cached learned R with
    zero W/R cannot affect E[1]; E[2] is its first potentially nonzero effect.
    This is structural eligibility, not a promise of excitation on silence.
    """
    if config.variant == "kf" or config.transition == 0:
        raise ValueError("processor has no trainable influence on complete loss windows")
    if config.variant == "covariance_only" and config.traditional_reference == "aligned_playback":
        return max(4, delay//hop+3)*hop
    if config.variant in ("full", "covariance_only"):
        return 4*hop
    initially_zero = not any((config.initial_weight_real, config.initial_weight_imag,
                              config.initial_reference_real, config.initial_reference_imag))
    return (3 if config.reference_index == "algorithm3_cache" and initially_zero else 2)*hop


def prefix_terms(model, scene, hop, policy, *, detector_config=None, event_details=None):
    prefix = len(scene.target)
    minimum = minimum_training_samples(model.config, hop, scene.delay)
    if prefix < minimum:
        return None, 0, prefix, None
    event = None
    detector = MicrophoneDetector(scene.sample_rate, detector_config) if policy == "prefix" else None
    try:
        n, c, _, _ = run_batch(model, [scene], hop, diagnostics=False, observe_microphone=detector)
        return n, c, prefix, event
    except HowlingDetected as exc:
        event = exc.sample
        if event_details is not None:
            event_details.update(reason=exc.reason, **exc.metrics)
    # Replay complete hops strictly before the triggering hop, from the same zero state.
    prefix = (event // hop) * hop
    if prefix < minimum:
        return None, 0, prefix, event
    n, c, _, _ = run_batch(model, [replace(scene, target=scene.target[:prefix])], hop, diagnostics=False)
    return n, c, prefix, event


def train_epoch(model, optimizer, manifest, entries, cfg, step, log, context, *, engine="legacy"):
    if engine == "parallel":
        from src.fast_training import train_epoch_parallel
        return train_epoch_parallel(model, optimizer, manifest, entries, cfg, step, log, context,
                                    DetectorConfig(**cfg.get("detector", {})), minimum_training_samples)
    model.train()
    total_loss = points = planned_points = triggered = retained = samples = skipped = 0
    hop = cfg["hop"]
    detector_config = DetectorConfig(**cfg.get("detector", {}))
    for offset in range(0, len(entries), cfg["batch_size"]):
        batch = entries[offset:offset+cfg["batch_size"]]
        # Accumulate one sentence graph at a time; external gains and delays can differ.
        normalizer = sum((e["target_samples"]//hop-1)*(hop+1) for e in batch)
        optimizer.zero_grad(set_to_none=True)
        count = 0
        details = []
        for entry in batch:
            context.update(scene=entry["id"], step=step, batch_offset=offset)
            s = manifest.load_scene(entry, device=cfg["device"])
            if len(s.target) != entry["target_samples"] or len(s.target) < 2*hop:
                raise ValueError(f"invalid target length for {s.id}")
            event_details = {}
            minimum = minimum_training_samples(model.config, hop, s.delay)
            n, c, length, event = prefix_terms(model, s, hop, cfg["training_policy"],
                                              detector_config=detector_config, event_details=event_details)
            if c:
                if not torch.isfinite(n):
                    raise FloatingPointError(f"non-finite training loss for {s.id}")
                (n/normalizer).backward()
                total_loss += n.detach().item()
                count += c
            triggered += int(event is not None)
            retained += length if c else 0
            skipped += int(not c)
            samples += len(s.target)
            details.append(dict(id=s.id, gain=s.gain, delay=s.delay, target_samples=len(s.target),
                                retained_samples=length, trigger_sample=event, points=c,
                                minimum_training_samples=minimum, used_samples=length if c else 0,
                                skip_reason="insufficient_dependency_frames" if not c else None,
                                trigger=event_details or None,
                                loss=n.detach().item()/c if c else None))
        norms = {}
        guard = None
        if count:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(normalizer/count)
            norms = branch_gradients(model)
            guard = guard_gradients(model, cfg.get("max_grad_norm"))
            optimizer.step()
            if not all(p.isfinite().all() for p in model.parameters()):
                raise FloatingPointError("non-finite parameter after Adam update")
            step += 1
        points += count
        planned_points += normalizer
        log.write(json.dumps(dict(step=step, gradients=norms, gradient_guard=guard, entries=details), allow_nan=False)+"\n")
        log.flush()
        if offset == 0 or (offset//cfg["batch_size"]+1) % 25 == 0:
            print(f"train {offset+len(batch)}/{len(entries)}  step={step}  triggers={triggered}", flush=True)
    if not points:
        raise RuntimeError("entire training epoch has no dependency-eligible loss windows")
    return step, dict(loss=total_loss/points, sentences=len(entries), triggers=triggered,
                      skipped_sentences=skipped,
                      retained_sample_fraction=retained/samples, retained_point_fraction=points/planned_points)


@torch.no_grad()
def validate(model, manifest, entries, cfg, log, *, engine="legacy"):
    if engine == "parallel":
        from src.fast_training import validate_parallel
        return validate_parallel(model, manifest, entries, cfg, log,
                                 DetectorConfig(**cfg.get("detector", {})))
    model.eval()
    failed = points = 0
    coverage = []
    total = 0.0
    hop = cfg["hop"]
    for index, entry in enumerate(entries, 1):
        s = manifest.load_scene(entry, device=cfg["device"])
        row = dict(id=s.id, gain=s.gain, delay=s.delay)
        try:
            n, c, _, result = run_batch(model, [s], hop, diagnostics=False,
                                        observe_microphone=MicrophoneDetector(s.sample_rate, DetectorConfig(**cfg.get("detector", {}))),
                                        observation_samples=2*s.sample_rate)
            length = len(s.target)
            aligned = result.output[0, hop:hop+length].double()
            error = (aligned-s.target).square().mean().sqrt().item()
            tail = result.feedback[0, length:length+2*s.sample_rate].double().square().mean().sqrt().item()
            if not all(math.isfinite(v) for v in (n.item(), error, tail)):
                raise FloatingPointError("non-finite validation result")
            total += n.item()
            points += c
            row.update(failed=False, loss=n.item()/c, audio_rmse=error, tail_rms=tail, **audio_quality(aligned, s.target))
        except (HowlingDetected, FloatingPointError) as exc:
            failed += 1
            row.update(failed=True, reason=str(exc), trigger_sample=getattr(exc, "sample", None))
            row.update(trigger_reason=getattr(exc, "reason", None), trigger_metrics=getattr(exc, "metrics", None))
        from src.fast_training import run_parallel
        prefix_scene = replace(s, target=s.target[:round(s.sample_rate*.5)])
        prefix_result = run_parallel(model, [prefix_scene], hop, minimum=[2*hop],
            detector_config=DetectorConfig(**cfg.get("detector", {})), allow_nonfinite=True)
        row.update(common_prefix_loss=prefix_result.common_prefix_losses[0], common_prefix_seconds=.5)
        coverage_row(row, s, hop)
        coverage.append(row)
        log.write(json.dumps(row, allow_nan=False)+"\n")
        if index % 100 == 0:
            log.flush()
            print(f"validation {index}/{len(entries)}  failures={failed}", flush=True)
    return dict(sentences=len(entries), failed=failed, failure_rate=failed/len(entries),
                successful_points=points, loss=total/points if points else None, **coverage_summary(coverage, cfg.get("min_output_db", -12.)))


def partition(entries, split, inventory):
    voices, rooms = inventory
    selected = [e for e in entries if e["split"] == split]
    used = []
    for e in selected:
        v, r = voices[e["dry"]["id"]], rooms[e["ir_id"]]
        if (v["split"] != split or r["split"] != split or v["speaker_id"] != e["speaker_id"]
                or r["room_id"] != e["room_id"] or v["dry"] != e["dry"]
                or r["near_rir"] != e["near_rir"] or r["feedback_rir"] != e["feedback_rir"]
                or e.get("utterance_id", v["id"]) != v["id"] or e.get("source_sha256", v["sha256"]) != v["sha256"]):
            raise ValueError(f"scene does not match its prepared partition: {e['id']}")
        used.append(v["dry"]["id"])
    if not selected:
        raise ValueError(f"empty {split} partition")
    if split == "train" and (len(used) != len(set(used)) or set(used) != {k for k,v in voices.items() if v["split"] == split}):
        raise ValueError("each epoch must visit every training utterance exactly once")
    return selected


def epoch_path(dataset, epoch):
    return dataset / ("manifest.json" if epoch == 0 else f"manifest-epoch-{epoch:04}.json")


def train(args):
    data, output = args.dataset.resolve(), args.output.resolve()
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    if not math.isfinite(args.min_output_db):
        raise ValueError("min_output_db must be finite")
    gain_schedule = parse_gains(args.gain_curriculum)
    if min(args.stage_patience, args.stage_max_epochs) < 1 or not math.isfinite(args.stage_min_delta) or args.stage_min_delta <= 0:
        raise ValueError("stage patience, budget and delta must be positive")
    if args.resume and args.init_weights:
        raise ValueError("init_weights starts a new experiment and cannot be combined with resume")
    if min(args.epochs, args.batch_size, args.patience, args.threads) < 1 or not (0 < args.lr < math.inf):
        raise ValueError("epochs, batch size, patience, threads and learning rate must be positive")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    if device == "cpu":
        torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    pc = replace(ProcessorConfig.from_json(args.processor), seed=args.seed)
    if pc.variant == "kf":
        raise ValueError("select a processor with trainable branches")
    minimum_training_samples(pc, 64, 64)
    detector_config = DetectorConfig(args.growth_window_ms, args.growth_db, args.growth_steps, args.growth_min_rms)
    assets = json.loads((data/"assets.json").read_text())
    asset_config = assets.get("config", {})
    if asset_config.get("speech_split_policy") != SPEAKER_DISJOINT:
        raise ValueError("formal training requires a speaker-disjoint dataset")
    if pc.spectrum_normalization != "global":
        raise ValueError("formal training requires global spectrum normalization")
    if asset_config.get("spectrum_normalization") != "global_train_median_utterance_p95":
        raise ValueError("dataset assets lack a training-fitted global spectrum scale")
    spectrum_scale = asset_config.get("spectrum_scale")
    if not isinstance(spectrum_scale, (int, float)) or not math.isfinite(spectrum_scale) or spectrum_scale <= 0:
        raise ValueError("dataset training spectrum scale must be finite and positive")
    pc = replace(pc, spectrum_scale=float(spectrum_scale))
    inventory = ({r["dry"]["id"]:r for r in assets["speech"] if "dry" in r}, {r["id"]:r for r in assets["irs"]})
    base = Manifest(epoch_path(data, 0))
    fixed_path = data/"fixed-evaluation.json"
    fixed = Manifest(fixed_path) if fixed_path.is_file() else base
    if base.document.get("speech_split_policy") != SPEAKER_DISJOINT:
        raise ValueError("training manifest is not speaker-disjoint")
    if fixed.document.get("speech_split_policy") != SPEAKER_DISJOINT:
        raise ValueError("fixed evaluation manifest is not speaker-disjoint")
    if fixed.sample_rate != base.sample_rate or base.sample_rate != 16000 or pc.bins != 65:
        raise ValueError("formal training expects 16 kHz audio and 65 spectral bins")
    val_entries = partition(fixed.entries, "validation", inventory)
    cfg = dict(hop=64, batch_size=args.batch_size, lr=args.lr, device=device, seed=args.seed,
               gain_curriculum=list(gain_schedule), curriculum_policy="training_99pct_stage_budget_v2",
               stage_patience=args.stage_patience, stage_max_epochs=args.stage_max_epochs, stage_min_delta=args.stage_min_delta,
               selection_policy="fixed_population_audio_v2", min_output_db=args.min_output_db,
               max_grad_norm=args.max_grad_norm, optimizer_policy="global_norm_clip_v1", validation_common_prefix_seconds=.5,
               training_policy=args.training_policy, patience=args.patience, threads=args.threads,
               detector=asdict(detector_config), minimum_training_policy="branch_dependency_v1",
               manifest_sha256=base.hash, validation_sha256=fixed.hash, assets_sha256=sha256(data/"assets.json"))
    model = Processor(pc).to(device)
    if args.init_weights:
        checkpoint = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if checkpoint["processor_config"] != pc.to_dict():
            raise ValueError("initial weights processor configuration mismatch")
        model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    progress = dict(next_epoch=0, best_epoch=None, best_key=None, stale=0, gain_stage=0)
    step = 0
    if args.resume:
        snapshot = json.loads((output/"config.json").read_text())
        if snapshot["config"] != cfg or snapshot["processor"] != pc.to_dict():
            raise ValueError("resume configuration or dataset identity changed")
        completed = sorted(output.glob("epoch-*/checkpoint.pt"), key=lambda p: int(p.parent.name[6:]))
        if completed:
            last = completed[-1]
            step = restore_checkpoint(last, model, optimizer, base.hash, cfg, [])
            progress = torch.load(last, map_location="cpu", weights_only=True)["progress"]
            if sha256(epoch_path(data, progress["next_epoch"]-1)) != progress["epoch_manifest_sha256"]:
                raise ValueError("completed epoch manifest changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        sources = [Path(__file__), *sorted(Path(__file__).parent.joinpath("src").rglob("*.py"))]
        write_json(output/"config.json", dict(config=cfg, processor=pc.to_dict(), epochs=args.epochs,
                   initial_weights=None if args.init_weights is None else dict(path=str(args.init_weights.resolve()), sha256=sha256(args.init_weights)),
                   dataset=str(data), source_sha256={str(p):sha256(p) for p in sources}))
        write_json(output/"environment.json", environment())
    # Execution backend is recorded separately: old optimizer/data configuration
    # remains resumable, while every backend/source transition is auditable.
    write_json(output/f"execution-{time.time_ns()}.json", dict(engine=args.engine,
               resumed=args.resume, starting_epoch=progress["next_epoch"],
               source_sha256={str(p): sha256(p) for p in
                   [Path(__file__), *sorted(Path(__file__).parent.joinpath("src").rglob("*.py"))]}))
    print(f"device={device} engine={args.engine} batch_size={args.batch_size}", flush=True)
    for epoch in range(progress["next_epoch"], args.epochs):
        if progress.get("stage_stop_reason"):
            break
        stage = progress["gain_stage"]
        multiplier = gain_schedule[stage]
        if multiplier == 1 and progress["stale"] >= args.patience:
            break
        path = epoch_path(data, epoch)
        if epoch and not path.is_file():
            try:
                new_epoch(data, epoch)
            except FileExistsError:
                if not path.is_file():
                    raise
        mf = base if epoch == 0 else Manifest(path)
        if mf.document.get("train_epoch") != epoch or mf.sample_rate != base.sample_rate:
            raise ValueError(f"unexpected epoch manifest: {path}")
        entries = partition(mf.entries, "train", inventory)
        context = dict(epoch=epoch, epoch_manifest_sha256=mf.hash, training_gain_multiplier=multiplier)
        print(f"epoch {epoch+1}/{args.epochs}: {len(entries)} train, {len(val_entries)} validation; training gain multiplier={multiplier:g}", flush=True)
        start = time.monotonic()
        # Publish checkpoint, logs and metrics together; resume only from complete epoch directories.
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staging = Path(temp)/"epoch"
            staging.mkdir()
            try:
                with (staging/"train.jsonl").open("w") as stream:
                    step, train_metrics = train_epoch(model, optimizer, TrainingGain(mf, multiplier), entries, cfg, step, stream, context, engine=args.engine)
                with (staging/"validation.jsonl").open("w") as stream:
                    val = validate(model, fixed, val_entries, cfg, stream, engine=args.engine)
            except Exception as exc:
                write_json(staging/"failure.json", dict(context, reason=repr(exc)))
                save_checkpoint(staging/"failure.pt", model, optimizer, context.get("step", step), base.hash, cfg, [], resumable=False)
                staging.rename(output/f"failure-{epoch:04}-{time.time_ns()}")
                raise
            key = selection_key(val)
            val["checkpoint_eligible"] = key is not None
            if val["checkpoint_eligible"] and (progress["best_key"] is None or key < progress["best_key"]):
                progress.update(best_key=key, best_epoch=epoch, stale=0)
            else:
                progress["stale"] += 1
            progress['gain_stage'] = next_stage(stage, gain_schedule, train_metrics)
            if multiplier < 1:
                progress = update_stage_monitor(progress, stage, progress['gain_stage'], train_metrics,
                    patience=args.stage_patience, max_epochs=args.stage_max_epochs, min_delta=args.stage_min_delta)
                progress['stale'] = 0
            progress.update(next_epoch=epoch+1, epoch_manifest_sha256=mf.hash, last_training_gain_multiplier=multiplier)
            metrics = dict(epoch=epoch, step=step, engine=args.engine, training=train_metrics, validation=val,
                           training_gain_multiplier=multiplier, trained_at_original_gain=multiplier==1,
                           seconds=time.monotonic()-start, **progress)
            write_json(staging/"metrics.json", metrics)
            save_checkpoint(staging/"checkpoint.pt", model, optimizer, step, base.hash, cfg, [], progress=progress)
            staging.rename(output/f"epoch-{epoch:04}")
            print(json.dumps(metrics, allow_nan=False), flush=True)
    best = progress["best_epoch"]
    stop_reason = progress.get("stage_stop_reason") or (
        "validation_patience" if progress.get("last_training_gain_multiplier") == 1
        and progress["stale"] >= args.patience else "epoch_budget_exhausted")
    summary = dict(progress, step=step, stop_reason=stop_reason, last_epoch_at_original_gain=progress.get("last_training_gain_multiplier")==1, best_checkpoint=None if best is None else f"epoch-{best:04}/checkpoint.pt")
    with tempfile.NamedTemporaryFile(dir=output, mode="w", delete=False) as f:
        json.dump(summary, f, indent=2)
    os.replace(f.name, output/"summary.json")
    print(f"completed epochs={progress['next_epoch']}  stop_reason={stop_reason}  best checkpoint={summary['best_checkpoint']}", flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("data/aishell1_speaker_disjoint_v1"))
    p.add_argument("--processor", type=Path, default=Path("configs/processor.json"))
    p.add_argument("--output", type=Path, default=Path("experiments/formal"))
    p.add_argument("--epochs", type=int, default=30, help="total epoch budget including completed epochs")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--min-output-db", type=float, default=-12.,
                   help="engineering checkpoint eligibility floor; also requires beating silence RMSE")
    p.add_argument("--stage-patience", type=int, default=4)
    p.add_argument("--stage-max-epochs", type=int, default=8)
    p.add_argument("--stage-min-delta", type=float, default=.002)
    p.add_argument("--gain-curriculum", default="1",
                   help="engineering training gain multipliers, e.g. 0.1,0.2,0.4,0.7,1; validation unchanged")
    p.add_argument("--max-grad-norm", type=float, default=10.0,
                   help="engineering global gradient clipping threshold, recorded in checkpoint")
    p.add_argument("--init-weights", type=Path,
                   help="new experiment: load model weights only, with fresh Adam and early stopping")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    p.add_argument("--training-policy", choices=["prefix","full"], default="prefix",
                   help="prefix trains on complete hops before howling; full always unrolls the whole sentence")
    p.add_argument("--engine", choices=["parallel", "legacy"], default="parallel",
                   help="parallel batches heterogeneous scenes; legacy is the serial numerical reference")
    p.add_argument("--resume", action="store_true", help="continue the last complete epoch checkpoint in --output")
    p.add_argument("--growth-window-ms", type=float, default=20.0)
    p.add_argument("--growth-db", type=float, default=1.0, help="minimum RMS rise per window in dB")
    p.add_argument("--growth-steps", type=int, default=3, help="required consecutive RMS increases")
    p.add_argument("--growth-min-rms", type=float, default=1.0, help="current RMS must also exceed this level")
    return train(p.parse_args(argv))


if __name__ == "__main__":
    main()
