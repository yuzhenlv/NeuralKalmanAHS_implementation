import argparse
import json
from pathlib import Path

import numpy as np

from src.data.scene import debug_scene
from src.models.kalman import Kalman
from src.simulation.loop import simulate


def main():
    parser = argparse.ArgumentParser(description="Run a synthetic NeuralKalmanAHS framework check")
    parser.add_argument("--config", type=Path, default=Path("configs/debug.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    hop = config["hop"]
    target, rir = debug_scene(config["samples"], config["seed"])
    model = Kalman(hop + 1, config["transition"], config["alpha"], config["smoothing"])
    output, feedback = simulate(target, rir, config["delay"], config["gain"], hop, model.step)
    active = np.flatnonzero(np.abs(feedback) > 1e-12)
    report = json.dumps(dict(config=config, samples=len(output),
                             first_return=int(active[0]) if active.size else None,
                             peak_feedback=float(np.max(np.abs(feedback)))), indent=2, allow_nan=False)
    print(report)
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            print(report, file=handle)


if __name__ == "__main__":
    main()
