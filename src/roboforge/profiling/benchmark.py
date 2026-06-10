"""Benchmark harness for tokenization efficiency and policy inference throughput.

Design notes:
    * Latency is reported as p50/p95/p99 over individually-timed iterations (mean
      throughput alone hides tail behavior, and the tail is what breaks a 50 Hz
      control loop).
    * The policy benchmark prefers PyTorch + CUDA when installed (``pip install
      roboforge[gpu]``) and transparently falls back to a NumPy implementation of the
      same MLP, so the harness runs anywhere — CI included. On CUDA we synchronize
      around each timed iteration and emit NVTX ranges so runs line up in Nsight
      Systems traces.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from roboforge.profiling.tokenizer import FASTTokenizer
from roboforge.schema import NUM_JOINTS
from roboforge.telemetry import HumanoidSimulator

OBS_DIM = NUM_JOINTS * 2 + 9  # positions + velocities + IMU


@dataclass
class BenchmarkResult:
    name: str
    device: str
    params: dict[str, float | int | str] = field(default_factory=dict)
    throughput: float = 0.0  # items/s (steps/s for tokenizer, samples/s for policy)
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0
    latency_ms_p99: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "device": self.device,
            "params": self.params,
            "throughput": round(self.throughput, 1),
            "latency_ms": {
                "p50": round(self.latency_ms_p50, 4),
                "p95": round(self.latency_ms_p95, 4),
                "p99": round(self.latency_ms_p99, 4),
            },
            "metrics": self.metrics,
        }


def _timed(fn: Callable[[], object], iters: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return times


def _latency_stats(times: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(times) * 1e3
    return tuple(float(np.percentile(arr, p)) for p in (50, 95, 99))  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Tokenizer benchmark
# --------------------------------------------------------------------------------------


def make_action_chunks(
    n_chunks: int, chunk_size: int = 50, seed: int = 0
) -> list[np.ndarray]:
    """Cut simulated walking episodes into fixed-size action chunks."""
    chunks: list[np.ndarray] = []
    i = 0
    while len(chunks) < n_chunks:
        sim = HumanoidSimulator(f"bench-{i}", gait_hz=1.0 + 0.07 * (i % 8), seed=seed + i)
        ep = sim.generate_episode(num_steps=chunk_size * 4)
        actions = ep.action.astype(np.float64)
        for j in range(0, actions.shape[0] - chunk_size + 1, chunk_size):
            chunks.append(actions[j : j + chunk_size])
            if len(chunks) == n_chunks:
                break
        i += 1
    return chunks


def benchmark_tokenizer(
    chunk_size: int = 50,
    n_train: int = 64,
    n_eval: int = 32,
    n_merges: int = 256,
    scale: float = 25.0,
    iters: int = 50,
    seed: int = 0,
) -> BenchmarkResult:
    """Measure FAST tokenizer compression, fidelity, and encode/decode latency."""
    train = make_action_chunks(n_train, chunk_size, seed=seed)
    eval_ = make_action_chunks(n_eval, chunk_size, seed=seed + 10_000)

    tok = FASTTokenizer(chunk_size=chunk_size, scale=scale, n_merges=n_merges)
    fit_start = time.perf_counter()
    tok.fit(train)
    fit_s = time.perf_counter() - fit_start

    quality = tok.evaluate(eval_)

    sample = eval_[: min(8, len(eval_))]
    times = _timed(lambda: [tok.encode(c) for c in sample], iters=iters, warmup=5)
    p50, p95, p99 = _latency_stats([t / len(sample) for t in times])
    steps_per_s = (len(sample) * chunk_size * iters) / sum(times)

    return BenchmarkResult(
        name="fast_tokenizer",
        device="cpu",
        params={
            "chunk_size": chunk_size,
            "action_dim": NUM_JOINTS,
            "n_merges": n_merges,
            "scale": scale,
        },
        throughput=steps_per_s,
        latency_ms_p50=p50,
        latency_ms_p95=p95,
        latency_ms_p99=p99,
        metrics={**quality, "bpe_fit_s": round(fit_s, 2)},
    )


# --------------------------------------------------------------------------------------
# Policy inference benchmark
# --------------------------------------------------------------------------------------


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "torch-cpu"
    except ImportError:
        return "numpy"


@contextlib.contextmanager
def _nvtx_range(name: str, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    import torch

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


class _NumpyMLP:
    """Reference MLP policy: obs -> hidden^L -> joint targets."""

    def __init__(self, hidden: int, layers: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        dims = [OBS_DIM] + [hidden] * layers + [NUM_JOINTS]
        self.weights = [
            rng.normal(0, np.sqrt(2 / d_in), (d_in, d_out)).astype(np.float32)
            for d_in, d_out in zip(dims, dims[1:], strict=False)
        ]
        self.biases = [np.zeros(d, dtype=np.float32) for d in dims[1:]]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=False):
            x = np.tanh(x @ w + b)
        return x @ self.weights[-1] + self.biases[-1]


def benchmark_policy(
    batch_sizes: tuple[int, ...] = (1, 16, 128),
    hidden: int = 512,
    layers: int = 4,
    iters: int = 100,
    warmup: int = 10,
    device: str = "auto",
    seed: int = 0,
) -> list[BenchmarkResult]:
    """Sweep batch sizes and report latency percentiles + throughput per config."""
    resolved = _resolve_device(device)
    results = []
    for batch in batch_sizes:
        if resolved in ("cuda", "torch-cpu"):
            times = _bench_torch(batch, hidden, layers, iters, warmup, resolved, seed)
        else:
            model = _NumpyMLP(hidden, layers, seed=seed)
            x = np.random.default_rng(seed).normal(0, 1, (batch, OBS_DIM)).astype(np.float32)
            times = _timed(lambda m=model, xb=x: m(xb), iters=iters, warmup=warmup)
        p50, p95, p99 = _latency_stats(times)
        results.append(
            BenchmarkResult(
                name="policy_inference",
                device=resolved,
                params={"batch": batch, "hidden": hidden, "layers": layers},
                throughput=batch * iters / sum(times),
                latency_ms_p50=p50,
                latency_ms_p95=p95,
                latency_ms_p99=p99,
                metrics={
                    "control_budget_50hz_ok": float(p99 < 20.0),
                },
            )
        )
    return results


def _bench_torch(
    batch: int, hidden: int, layers: int, iters: int, warmup: int, device: str, seed: int
) -> list[float]:
    import torch

    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" else "cpu")
    dims = [OBS_DIM] + [hidden] * layers
    mods: list[torch.nn.Module] = []
    for d_in, d_out in zip(dims, dims[1:], strict=False):
        mods += [torch.nn.Linear(d_in, d_out), torch.nn.Tanh()]
    mods.append(torch.nn.Linear(hidden, NUM_JOINTS))
    model = torch.nn.Sequential(*mods).to(dev).eval()
    x = torch.randn(batch, OBS_DIM, device=dev)
    use_cuda = dev.type == "cuda"

    @torch.inference_mode()
    def run() -> None:
        with _nvtx_range(f"policy_b{batch}", use_cuda):
            model(x)
        if use_cuda:
            torch.cuda.synchronize()

    return _timed(run, iters=iters, warmup=warmup)
