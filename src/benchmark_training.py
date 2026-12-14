"""Compare reference and parallel backends without changing training artifacts."""
import argparse
import copy
from dataclasses import replace
import json
import time

import torch

from main import DetectorConfig, minimum_training_samples, prefix_terms
from src.data.manifest import Manifest
from src.fast_training import run_parallel
from src.models.processor import Processor, ProcessorConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/aishell1_speaker_disjoint_v1/manifest.json')
    p.add_argument('--processor', default='configs/processor.json')
    p.add_argument('--device', default='cuda')
    p.add_argument('--samples', type=int, default=4096, help='prefix length for bounded benchmark; 0 for complete sentences')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    if args.samples < 0 or args.batch_size < 1 or args.repeats < 1:
        p.error('invalid benchmark sizes')
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = Processor(ProcessorConfig.from_json(args.processor)).to(args.device)
    manifest = Manifest(args.manifest)
    scenes = manifest.scenes('train', device=args.device, limit=args.batch_size)
    if args.samples:
        scenes = [replace(s, target=s.target[:args.samples]) for s in scenes]
    minimum = [minimum_training_samples(model.config,64,s.delay) for s in scenes]
    cuda = torch.device(args.device).type == 'cuda'
    def sync():
        if cuda:
            torch.cuda.synchronize(args.device)
    reports = {}
    gradients = {}
    for engine in ('legacy', 'parallel'):
        current = copy.deepcopy(model)
        if current.reference_net is not None:
            current.reference_net.lstm.flatten_parameters()
        seconds = []
        peak = 0
        # One warmup plus measured repetitions, all from the same model parameters.
        for repeat in range(args.repeats+1):
            current.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.reset_peak_memory_stats(args.device)
            sync()
            start = time.perf_counter()
            if engine == 'legacy':
                counts, events, retained = [], [], []
                planned = sum((len(s.target)//64-1)*65 for s in scenes)
                value = 0.
                for scene in scenes:
                    n,c,length,event = prefix_terms(current,scene,64,'prefix')
                    counts.append(c)
                    events.append(event)
                    retained.append(length)
                    if c:
                        (n/planned).backward()
                        value += n.detach().item()
                    del n
                count = sum(counts)
                if count:
                    for parameter in current.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(planned/count)
                loss = model._precision.new_tensor(value/count) if count else None
            else:
                result = run_parallel(current,scenes,64,minimum=minimum,detector_config=DetectorConfig())
                counts, retained = result.counts, result.retained
                events = [e['sample'] if e else None for e in result.events]
                count = sum(counts)
                loss = result.numerators.sum()/count if count else None
            if loss is None:
                raise RuntimeError('benchmark has no trainable windows')
            if engine == 'parallel':
                loss.backward()
            sync()
            elapsed = time.perf_counter()-start
            if repeat:
                seconds.append(elapsed)
            value = loss.item()
            if cuda:
                peak = max(peak,torch.cuda.max_memory_allocated(args.device))
            if engine == 'parallel':
                del result
            del loss
        gradients[engine] = torch.cat([v.grad.detach().flatten().cpu() for v in current.parameters()])
        reports[engine] = dict(seconds=seconds, mean_seconds=sum(seconds)/len(seconds),
                               peak_allocated_bytes=peak if cuda else None, loss=value,
                               counts=counts, events=events, retained=retained)
        del current
    left,right = reports['legacy'],reports['parallel']
    if (left['counts'],left['events'],left['retained']) != (right['counts'],right['events'],right['retained']):
        raise AssertionError('detector or loss window mismatch')
    torch.testing.assert_close(torch.tensor(left['loss']), torch.tensor(right['loss']),rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(gradients['legacy'],gradients['parallel'],rtol=3e-3,atol=2e-5)
    reports.update(device=args.device, torch=torch.__version__, samples=[len(s.target) for s in scenes],
                   speedup=left['mean_seconds']/right['mean_seconds'],
                   gradient_max_absolute_error=(gradients['legacy']-gradients['parallel']).abs().max().item())
    print(json.dumps(reports,indent=2))


if __name__ == '__main__':
    main()
