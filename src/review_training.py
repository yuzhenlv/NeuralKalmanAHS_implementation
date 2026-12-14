"""Post-training diagnostics, including independent-loop controls and length stress."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from src.data.manifest import Manifest
from src.models.processor import Processor, ProcessorConfig
from src.simulation.torch_loop import simulate_torch
from src.training import run_batch, target_spectra, magnitude_terms


def review(run, output):
    run, output = Path(run), Path(output)
    snapshot = json.loads((run/"config.json").read_text(encoding="utf-8"))
    config = snapshot["train_config"]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    hop = config["hop"]
    manifest = Manifest(snapshot["manifest_path"])
    if manifest.hash != snapshot["manifest_hash"]:
        raise ValueError("Manifest changed since training.")
    dtype = getattr(torch, config["dtype"])
    model = Processor(ProcessorConfig(**snapshot["processor_config"])).to(dtype=dtype, device=config["device"])
    models = {}
    for label, filename in (("initial", "initial.pt"), ("trained", "final.pt")):
        candidate = Processor(model.config).to(dtype=dtype, device=config["device"])
        candidate.load_state_dict(torch.load(run/filename, weights_only=True, map_location=config["device"])["model"])
        models[label] = candidate
    rows = []
    with torch.no_grad():
        for split in ("train", "validation"):
            for scene in manifest.scenes(split, dtype=dtype, device=config["device"], limit=config["batch_size"]):
                for mode in ("initial", "trained", "bypass", "zero_output"):
                    if mode in models:
                        total, count, stats, result = run_batch(models[mode], [scene], hop)
                    else:
                        spectra = []
                        def process(y):
                            e = y if mode == "bypass" else torch.zeros_like(y)
                            spectra.append(e)
                            return e
                        result = simulate_torch(scene.target[None], scene.feedback_ir, scene.delay,
                                                scene.gain, hop, process)
                        E = torch.stack(spectra, dim=1)
                        S = target_spectra(scene.target[None], result.input_lengths, hop, E.shape[1])
                        total, count = magnitude_terms(E, S, result.input_lengths, hop)
                    length = scene.target.numel()
                    aligned = result.output[0, hop:hop+length]
                    # Reanalysis detects discrepancy between free spectral E and audible WOLA output.
                    audible = target_spectra(aligned[None], result.input_lengths, hop, (length+hop-1)//hop+1)
                    clean = target_spectra(scene.target[None], result.input_lengths, hop, audible.shape[1])
                    audible_total, audible_count = magnitude_terms(audible, clean, result.input_lengths, hop)
                    rms = aligned.square().mean().sqrt()
                    target_rms = scene.target.square().mean().sqrt()
                    rows.append(dict(id=scene.id, split=split, mode=mode, spectral_mae=(total/count).item(),
                                     audible_reanalysis_mae=(audible_total/audible_count).item(),
                                     waveform_rmse=(aligned-scene.target).square().mean().sqrt().item(),
                                     level_change_db=(20*torch.log10(rms.clamp_min(1e-12)/target_rms)).item()))
        scene = manifest.scenes("train", dtype=dtype, device=config["device"], limit=1)[0]
        long_scene = replace(scene, id=scene.id+"-repeated-4x", target=scene.target.repeat(4))
        total, count, stats, _ = run_batch(models["trained"], [long_scene], hop)
        long_check = dict(scope="synthetic repetition stress, not unseen speech", spectral_mae=(total/count).item(), groups=stats)
    lines = [json.loads(line) for line in (run/"training.jsonl").read_text().splitlines()]
    gradient_ranges = {name: [min(row["gradients"][name] for row in lines), max(row["gradients"][name] for row in lines)]
                       for name in lines[0]["gradients"]}
    result = dict(scope=manifest.document["scope"], controls=rows, long_check=long_check,
                  gradient_norm_min_max=gradient_ranges,
                  optimizer_step_seconds_min_mean_max=[min(row["seconds"] for row in lines),
                      sum(row["seconds"] for row in lines)/len(lines), max(row["seconds"] for row in lines)],
                  failures=[], notes=["PESQ/SDR and human listening have not been evaluated.",
                                      "Test split was not evaluated or used to tune training."])
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(dict(controls=rows, gradient_norm_min_max=gradient_ranges,
                         long_P_max=stats["quantiles_min_p01_p50_p99_max"]["P"][-1]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    review(args.run, args.output)
