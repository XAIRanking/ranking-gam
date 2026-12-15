"""Looped versus vectorized item towers: output equality, forward and backward time, peak memory.

python tests/benchmark.py [--features 136] [--lists 32] [--list-size 100] [--repeats 20] [--device cpu]

Times the item towers only, with hidden sizes 16 and 8 and batch norm on, in training mode with dropout 0.
Each memory figure comes from a fresh subprocess that runs one forward and one backward pass.
"""
import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time

import torch
from torch import nn

from ranking_gam.models.subnetworks import GroupedTower

HIDDEN = (16, 8)
WARMUP = 3


class LoopedTowers(nn.Module):
    """One single-group tower per feature, with weights copied from a vectorized tower. [N, D, 1] -> [N, D, 1]."""

    def __init__(self, vectorized: GroupedTower, features: int):
        super().__init__()
        self.towers = nn.ModuleList(GroupedTower(1, 1, HIDDEN, 1, dropout=0.0) for _ in range(features))
        state = vectorized.state_dict()
        for d, tower in enumerate(self.towers):
            tower.load_state_dict({k: v[d : d + 1].clone() for k, v in state.items()})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([tower(x[:, d : d + 1]) for d, tower in enumerate(self.towers)], dim=1)


def build(features: int, device: torch.device) -> GroupedTower:
    """Vectorized tower with random batch-norm statistics, so that evaluation mode is not trivial."""
    torch.manual_seed(0)
    vectorized = GroupedTower(features, 1, HIDDEN, 1, dropout=0.0).to(device)
    with torch.no_grad():
        for name, buffer in vectorized.named_buffers():
            if name.endswith("mean"):
                buffer.uniform_(-1, 1)
            else:
                buffer.uniform_(0.5, 2)
    return vectorized


def _now(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def forward_step(model, x, device) -> float:
    start = _now(device)
    model(x)
    return _now(device) - start


def backward_step(model, x, device) -> float:
    model.zero_grad(set_to_none=True)
    loss = model(x).sum()  # untimed forward pass that builds the graph
    start = _now(device)
    loss.backward()
    return _now(device) - start


def median_ms(step, repeats: int) -> float:
    for _ in range(WARMUP):
        step()
    return statistics.median(step() for _ in range(repeats)) * 1e3


def maxrss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, kilobytes on Linux


def worker(args) -> dict:
    """Runs one forward and one backward pass in this fresh process and reports the peak memory."""
    device = torch.device(args.device)
    vectorized = build(args.features, device)
    model = vectorized if args.variant == "vectorized" else LoopedTowers(vectorized, args.features).to(device)
    x = torch.randn(args.lists * args.list_size, args.features, 1, generator=torch.Generator().manual_seed(1)).to(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device) / 2**20
    else:
        base = maxrss_mb()
    model(x).sum().backward()
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else maxrss_mb()
    return {"peak_mb": peak, "delta_mb": peak - base}


def peak_in_subprocess(variant: str, args) -> dict:
    command = [sys.executable, __file__, "--worker", variant, "--features", str(args.features),
               "--lists", str(args.lists), "--list-size", str(args.list_size), "--device", args.device]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=int, default=136)
    parser.add_argument("--lists", type=int, default=32)
    parser.add_argument("--list-size", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worker", choices=["vectorized", "looped"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        args.variant = args.worker
        print(json.dumps(worker(args)))
        return

    device = torch.device(args.device)
    memory = {name: peak_in_subprocess(name.lower(), args) for name in ("Looped", "Vectorized")}  # before any model
    vectorized = build(args.features, device)
    looped = LoopedTowers(vectorized, args.features).to(device)
    n = args.lists * args.list_size
    x = torch.randn(n, args.features, 1, generator=torch.Generator().manual_seed(1)).to(device)

    vectorized.eval()
    looped.eval()
    with torch.no_grad():
        difference = (vectorized(x) - looped(x)).abs().max().item()
    assert difference <= 1e-5, f"outputs differ by {difference} in evaluation mode"
    vectorized.train()
    looped.train()

    timings = {}
    for name, model in (("Looped", looped), ("Vectorized", vectorized)):
        timings[name] = (median_ms(lambda: forward_step(model, x, device), args.repeats),
                         median_ms(lambda: backward_step(model, x, device), args.repeats))

    what = ("CUDA max_memory_allocated" if device.type == "cuda"
            else "ru_maxrss, a process-wide high-water mark")
    print(f"Platform: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, device {device}")
    print(f"{args.features} features, {args.lists} lists of {args.list_size} documents, hidden {HIDDEN}, "
          f"median of {args.repeats} runs after {WARMUP} warm-ups, dropout 0, training mode")
    print("Outputs equal in evaluation mode: max absolute difference "
          f"{difference:.2e}. Peak memory: {what} of a fresh process running one forward and one backward pass; "
          "the last column subtracts the value measured just before the first forward pass.")
    print()
    print("| Variant | Forward (ms) | Backward (ms) | Peak memory (MB) | Peak minus baseline (MB) |")
    print("|---|---:|---:|---:|---:|")
    for name in ("Looped", "Vectorized"):
        fwd, bwd = timings[name]
        print(f"| {name} | {fwd:.2f} | {bwd:.2f} | {memory[name]['peak_mb']:.1f} | {memory[name]['delta_mb']:.1f} |")
    lf, lb = timings["Looped"]
    vf, vb = timings["Vectorized"]
    print()
    print(f"Looped / vectorized: forward {lf / vf:.2f}x, backward {lb / vb:.2f}x, "
          f"peak {memory['Looped']['peak_mb'] / memory['Vectorized']['peak_mb']:.2f}x, "
          f"peak minus baseline {memory['Looped']['delta_mb'] / max(memory['Vectorized']['delta_mb'], 1e-9):.2f}x")


if __name__ == "__main__":
    main()
