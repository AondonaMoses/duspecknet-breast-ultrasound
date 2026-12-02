import time

import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def model_size_mb(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values()) / (1024 ** 2)


@torch.no_grad()
def measure_latency(model, img_size, device, runs=50, warmup=10, batch_size=1):
    model.eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000
