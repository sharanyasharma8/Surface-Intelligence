import torch
from torch import nn

from surface_intelligence.evaluation.benchmarking import benchmark_forward_pass


def test_forward_pass_benchmark_returns_timing_metadata():
    model = nn.Conv2d(3, 3, kernel_size=1).eval()
    sample = torch.randn(2, 3, 16, 16)
    result = benchmark_forward_pass(
        model, sample, torch.device("cpu"), warmup=1, iterations=3
    )

    assert result["batch_size"] == 1
    assert result["measured_iterations"] == 3
    assert result["latency_ms_mean"] > 0
    assert result["peak_gpu_memory_mb"] is None
    assert result["device_name"]
    assert result["torch_cpu_threads"] > 0
