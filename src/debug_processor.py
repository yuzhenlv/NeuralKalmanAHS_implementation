"""Reproducible three-frame scalar oracle, independent of the KF update code."""

import argparse
import json
import platform
import sys
from pathlib import Path

import torch
from torch import nn

from src.models.processor import Processor, ProcessorConfig


class FixedBranch(nn.Module):
    """Fixed-output spy; h/c counters make recurrent reads/writes observable."""
    def __init__(self, value, reference=False):
        super().__init__()
        self.value, self.reference = value, reference
        self.inputs = []

    def initial_state(self, batch_size, *, device, dtype):
        shape = (2, batch_size, 1) if self.reference else (batch_size, 1)
        return tuple(torch.zeros(shape, device=device, dtype=dtype) for _ in range(2))

    def forward(self, *args, active=None):
        features, state = args[:-1], args[-1]
        self.inputs.append(features)
        selector = active.view(1, -1, 1) if self.reference else active[:, None]
        next_state = tuple(torch.where(selector, tensor + increment, tensor)
                           for tensor, increment in zip(state, (1, 2)))
        return torch.full_like(features[0].real, self.value), next_state


def serializable(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.is_complex():
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(item) for item in value]
    return value


def three_frame_audit(index, dtype=torch.float64):
    config = ProcessorConfig(
        reference_index=index, bins=1, reference_hidden=1, covariance_hidden=1,
        transition=0.9, alpha=0.5, smoothing=0.8,
        initial_weight_real=0.25, initial_weight_imag=-0.5,
        initial_reference_real=0.5, initial_reference_imag=0.25,
        initial_variance=0.75, initial_observation=0.2, initial_process=0.01,
    )
    ref, obs, proc = FixedBranch(0.5, True), FixedBranch(0.3), FixedBranch(0.02)
    model = Processor(config, reference_net=ref, observation_net=obs, process_net=proc).to(dtype=dtype)
    state = model.initial_state(1)
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    w, p, r, ss, dd, previous_e = 0.25 - 0.5j, 0.75, 0.5 + 0.25j, 0.2, 0.01, 0j
    rows, maxima = [], {}
    for m, y in enumerate((2 + 1j, 1 - 2j, -1 + 0.5j)):
        used_r = r if index == "algorithm3_cache" else 0.5 * y
        # Python scalar hand calculation: deliberately does not call either KF function.
        e = y - used_r * w
        denominator = max(p * abs(used_r)**2 + ss, 1e-12)
        k = p * used_r.conjugate() / denominator
        wn = 0.9 * (w + k * e)
        pn = 0.81 * (1 - 0.5 * (k * used_r).real) * p + dd
        actual_e, next_state, trace = model.step_with_trace(torch.tensor([[y]], dtype=complex_dtype), state)
        expected = dict(E=e, K=k, W_next=wn, P_next=pn, R_used=used_r,
                        R_written=0.5*y, observation_read=ss, process_read=dd,
                        observation_written=0.3, process_written=0.02,
                        process_net_input=abs(w), reference_residual_input=e if index == "algorithm3_cache" else previous_e)
        actual = dict(E=actual_e, K=trace["gain"], W_next=next_state.weight,
                      P_next=next_state.variance, R_used=trace["reference_used"],
                      R_written=next_state.reference, observation_read=state.observation,
                      process_read=state.process, observation_written=next_state.observation,
                      process_written=next_state.process, process_net_input=proc.inputs[-1][0],
                      reference_residual_input=ref.inputs[-1][1])
        errors = {key: abs(actual[key].item() - expected[key]) for key in expected}
        for key, error in errors.items():
            maxima[key] = max(maxima.get(key, 0), error)
        rows.append(dict(
            frame=m, input_y=y, expected=expected, errors=errors, trace=trace,
            cache_labels={
                "read_W_P_Psi": f"state[{m}] (initial values at m=0)",
                "R_used": ("initial R" if m == 0 else f"mask(Y[{m-1}], E[{m-1}]) * Y[{m-1}]")
                          if index == "algorithm3_cache" else f"mask(Y[{m}], E[{m-1}]) * Y[{m}] (E[-1]=0)",
                "write_W_P_Psi": f"state[{m+1}]",
                "recurrent_read_write": f"h,c[{m}] -> h,c[{m+1}], once per branch",
                "NNPsi2_read": f"abs(W[{m}]), before update",
            },
        ))
        state = next_state
        w, p, r, ss, dd, previous_e = wn, pn, 0.5*y, 0.3, 0.02, e
    return serializable(dict(index=index, dtype=str(dtype), fixture_config=config.to_dict(),
                             max_errors=maxima, frames=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/processor.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = ProcessorConfig.from_json(args.config)
    report = dict(environment=dict(python=sys.version, executable=sys.executable,
                                   torch=torch.__version__, platform=platform.platform(),
                                   cuda_available=torch.cuda.is_available()),
                  production_config=config.to_dict(),
                  audits=[three_frame_audit(index, dtype) for dtype in (torch.float64, torch.float32)
                          for index in ("algorithm3_cache", "equation12_current")])
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    for audit in report["audits"]:
        print(audit["dtype"], audit["index"], "max_errors:", audit["max_errors"])
        for row in audit["frames"]:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
