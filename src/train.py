"""Fixed-small-batch whole-utterance training with replayable checkpoints."""

import argparse
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import wave

import numpy as np
import torch

from src.data.manifest import Manifest, sha256
from src.models.processor import Processor, ProcessorConfig
from src.training import objective, branch_gradients, run_batch, feedback_gradient_check


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def save_checkpoint(path, model, optimizer, step, manifest_hash, train_config, sample_ids, baseline_loss=None,
                    resumable=True, progress=None):
    numpy_state = np.random.get_state()
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                   processor_config=model.config.to_dict(), train_config=train_config,
                   manifest_hash=manifest_hash, sample_ids=sample_ids, baseline_loss=baseline_loss, resumable=resumable,
                   torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                   numpy_rng=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    if progress is not None:
        payload["progress"] = progress
    torch.save(payload, path)


def restore_checkpoint(path, model, optimizer, manifest_hash, train_config, sample_ids):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not payload.get("resumable", True):
        raise ValueError("This is a failure diagnostic snapshot, not a completed-update checkpoint.")
    if payload["manifest_hash"] != manifest_hash or payload["processor_config"] != model.config.to_dict():
        raise ValueError("Checkpoint manifest or processor config mismatch.")
    old_config, new_config = dict(payload["train_config"]), dict(train_config)
    old_config.pop("steps", None)
    new_config.pop("steps", None)
    if old_config != new_config or payload["sample_ids"] != sample_ids:
        raise ValueError("Checkpoint training policy/sample IDs mismatch.")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    ns = payload["numpy_rng"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
    if payload["cuda_rng"]:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload["step"]


def write_wav(path, samples, sample_rate):
    samples = samples.detach().cpu().numpy()
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) >= 1:
        raise ValueError("Listening export would clip; no per-track normalization is allowed.")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.round(samples*32767).astype("<i2").tobytes())


def export_listening(model, scenes, hop, folder, label):
    folder.mkdir(exist_ok=True)
    with torch.no_grad():
        for i, scene in enumerate(scenes):
            _, _, _, result = run_batch(model, [scene], hop)
            length = scene.target.numel()
            tracks = dict(target=scene.target, microphone=scene.target + result.feedback[0, :length],
                          output=result.output[0, hop:hop+length])
            for name, samples in tracks.items():
                write_wav(folder/f"{i}-{label}-{name}.wav", samples, scene.sample_rate)


def environment():
    info = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), deterministic=torch.are_deterministic_algorithms_enabled(),
                threads=torch.get_num_threads())
    info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                        capture_output=True, text=True, check=True, timeout=30).stdout.splitlines()
    # Export exactly this Conda prefix without touching channels or installing packages.
    conda_python = Path(sys.prefix).parents[1] / ("python.exe" if sys.platform == "win32" else "bin/python")
    if conda_python.is_file():
        exported = subprocess.run([str(conda_python), "-m", "conda", "env", "export", "--prefix", sys.prefix, "--json"],
                                  capture_output=True, text=True, timeout=30)
        info["conda_export"] = json.loads(exported.stdout) if exported.returncode == 0 else exported.stderr
    return info


def train(manifest_path, processor_path, config_path, output, resume=None, steps=None):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if steps is not None:
        config["steps"] = steps
    required = dict(mode="fixed_batch_overfit", loss="magnitude_mae_full_windows",
                    acoustic_tail="excluded", target="full_near_convolution",
                    gradient_clipping=None, truncated_bptt=False)
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Unsupported training/loss/tail policy; use the documented step-5 schema.")
    for key in ("steps", "batch_size", "hop", "threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if config["dtype"] not in ("float32", "float64"):
        raise ValueError("dtype must be float32/float64.")
    if not 0 < config["acceptance_final_initial_ratio"] < 1:
        raise ValueError("acceptance_final_initial_ratio must be in (0,1).")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    dtype = getattr(torch, config["dtype"])
    manifest = Manifest(manifest_path)
    if manifest.sample_rate != config["sample_rate"]:
        raise ValueError("Training sample rate differs from the manifest.")
    scenes = manifest.scenes("train", dtype=dtype, device=config["device"], limit=config["batch_size"])
    validation = manifest.scenes("validation", dtype=dtype, device=config["device"], limit=config["batch_size"])
    if len(scenes) != config["batch_size"]:
        raise ValueError("Insufficient training examples for the requested fixed batch.")
    for scene in scenes + validation:
        if scene.target.numel() <= scene.delay + 3*config["hop"]:
            raise ValueError(f"Sentence must cover feedback arrival and complete loss windows: {scene.id}")
    model = Processor(ProcessorConfig.from_json(processor_path)).to(device=config["device"], dtype=dtype)
    if model.config.variant == "kf":
        raise ValueError("KF has no trainable networks.")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    sample_ids = [s.id for s in scenes]
    start = 0 if resume is None else restore_checkpoint(resume, model, optimizer, manifest.hash, config, sample_ids)
    baseline_loss = None if resume is None else torch.load(resume, map_location="cpu", weights_only=True).get("baseline_loss")
    if resume is not None and baseline_loss is None:
        raise ValueError("Resume checkpoint lacks the original baseline loss for acceptance.")
    if start >= config["steps"]:
        raise ValueError("Checkpoint already reached the requested number of steps.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = dict(scope=manifest.document["scope"], manifest_path=str(manifest.path), manifest_hash=manifest.hash,
                    train_config=config, processor_config=model.config.to_dict(), sample_ids=sample_ids,
                    resume=str(resume) if resume else None,
                    source_sha256={str(path.relative_to(Path(__file__).parent.parent)): sha256(path)
                                   for path in sorted(Path(__file__).parent.rglob("*.py"))})
    write_json(output/"config.json", snapshot)
    write_json(output/"environment.json", environment())
    write_json(output/"manifest.json", manifest.document)
    step = start
    initial_loss = None
    try:
        with torch.no_grad():
            initial, initial_diagnostics = objective(model, scenes, config["hop"])
            initial_loss = initial.item()
        if baseline_loss is None:
            baseline_loss = initial_loss
        write_json(output/"initial.json", dict(loss=initial_loss, groups=initial_diagnostics))
        save_checkpoint(output/"initial.pt", model, optimizer, start, manifest.hash, config, sample_ids, baseline_loss)
        export_listening(model, scenes, config["hop"], output/"audio", "before")
        write_json(output/"feedback_gradient.json", feedback_gradient_check())
        began = time.perf_counter()
        with (output/"training.jsonl").open("x", encoding="utf-8") as log:
            for step in range(start+1, config["steps"]+1):
                tick = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss, reports = objective(model, scenes, config["hop"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at optimizer step {step}")
                loss.backward()  # Full sentence, including the physical feedback computation graph.
                gradients = branch_gradients(model)
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError(f"Non-finite parameter after optimizer step {step}")
                item = dict(step=step, loss_before_update=loss.item(), gradients=gradients,
                            seconds=time.perf_counter()-tick, groups=reports)
                log.write(json.dumps(item, allow_nan=False)+"\n")
                log.flush()
                if step == start+1 or step % 10 == 0:
                    print(json.dumps({k: item[k] for k in ("step", "loss_before_update", "gradients", "seconds")}), flush=True)
        with torch.no_grad():
            final, diagnostics = objective(model, scenes, config["hop"])
            val_loss, val_reports = objective(model, validation, config["hop"]) if validation else (None, [])
        save_checkpoint(output/"final.pt", model, optimizer, step, manifest.hash, config, sample_ids, baseline_loss)
        export_listening(model, scenes, config["hop"], output/"audio", "after")
        # Replay the exact next optimizer update from the saved checkpoint.
        clone = Processor(model.config).to(device=config["device"], dtype=dtype)
        clone_optimizer = torch.optim.Adam(clone.parameters(), lr=config["learning_rate"])
        restore_checkpoint(output/"final.pt", clone, clone_optimizer, manifest.hash, config, sample_ids)
        for candidate, opt in ((model, optimizer), (clone, clone_optimizer)):
            opt.zero_grad(set_to_none=True)
            next_loss, _ = objective(candidate, scenes, config["hop"], diagnostics=False)
            next_loss.backward()
            opt.step()
        restore_error = max((a-b).abs().max().item() for a, b in zip(model.parameters(), clone.parameters()))
        if restore_error != 0:
            raise AssertionError(f"Next-update restore mismatch: {restore_error}")
        summary = dict(scope=manifest.document["scope"], initial_loss=initial_loss, baseline_loss=baseline_loss, final_loss=final.item(),
                       reduction_fraction=1-final.item()/max(baseline_loss, 1e-12), steps=step,
                       training_and_verification_seconds=time.perf_counter()-began,
                       checkpoint_next_update_max_error=restore_error,
                       validation_loss=val_loss.item() if val_loss is not None else None,
                       final_groups=diagnostics, validation_groups=val_reports,
                       accepted=bool(final.item() <= config["acceptance_final_initial_ratio"]*baseline_loss))
        write_json(output/"summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if not k.endswith("groups")}), flush=True)
        return summary
    except Exception as error:
        write_json(output/"failure.json", dict(step=step, sample_ids=sample_ids, error=repr(error),
                                             initial_loss=initial_loss, manifest_hash=manifest.hash))
        save_checkpoint(output/"failure.pt", model, optimizer, step, manifest.hash, config, sample_ids, baseline_loss,
                        resumable=False)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--processor", default=Path("configs/processor.json"), type=Path)
    parser.add_argument("--config", default=Path("configs/train_smoke.json"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override total optimizer steps; recorded in the run snapshot.")
    args = parser.parse_args()
    summary = train(args.manifest, args.processor, args.config, args.output, args.resume, args.steps)
    if not summary["accepted"]:
        raise SystemExit("Training finished, but the predefined loss-reduction criterion was not met.")


if __name__ == "__main__":
    main()
