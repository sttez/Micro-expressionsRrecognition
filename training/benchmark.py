"""Synthetic V3 inference microbenchmark, excluding capture, alignment and display."""
import argparse
from collections import deque
import json
from time import perf_counter

import numpy as np
import torch

from models.maf_bilstm import MAFBiLSTM


@torch.no_grad()
def measure(device, steps, length=32, size=128):
    torch.manual_seed(17)
    model = MAFBiLSTM().eval().to(device)
    images = torch.rand(1, length, 1, size, size, device=device)
    points = torch.rand(1, length, 136, device=device)
    flows = torch.rand(1, length-1, 2, size, size, device=device)
    frames = deque(maxlen=length)

    def full():
        return model(images, points, flows)

    def push(i):
        frames.append(model.encode_frame(images[:,i], points[:,i], flows[:,i-1] if i else None))

    for i in range(length):
        push(i)
    delta = float((model.forward_cached(frames)-full()).abs().max())
    if delta > 1e-4:
        raise RuntimeError(f'Unexpected cache divergence: {delta}')

    def cached():
        push(length-1)
        return model.forward_cached(frames)

    def timed(fn):
        def sync():
            if device.type == 'cuda':
                torch.cuda.synchronize()
        for _ in range(3):
            fn()
        sync()
        durations = []
        for _ in range(steps):
            start = perf_counter()
            fn()
            sync()
            durations.append(1000*(perf_counter()-start))
        return dict(mean_ms=float(np.mean(durations)), p95_ms=float(np.percentile(durations,95)))

    return dict(device=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                torch_version=str(torch.__version__), steps=steps, size=size, length=length,
                parameters=sum(p.numel() for p in model.parameters()), max_logit_error=delta,
                full=timed(full), cached=timed(cached))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Positive --steps required')
    if args.device == 'cpu':
        torch.set_num_threads(2)
    print(json.dumps(measure(torch.device(args.device),args.steps), indent=2))
