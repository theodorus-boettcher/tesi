#!/usr/bin/env python
"""
Computational cost benchmarking for segmentation models and router.

Measures: latency, throughput, peak GPU memory, FLOPs, and model size
for SegFormer, HRNet+OCR, and the MobileNetV3 router.

Usage:
    # Benchmark with trained checkpoints
    python scripts/benchmark.py \
        --configs configs/bottle_segformer.yaml configs/bottle_hrnet_ocr.yaml \
        --checkpoints experiments/segformer_bottle/checkpoints/best_model.pth \
                      experiments/hrnet_ocr_bottle/checkpoints/best_model.pth \
        --include-router \
        --router-checkpoint experiments/router/checkpoints/router_best.pth \
        --output-dir benchmark_results

    # Benchmark without trained checkpoints (random weights — still measures
    # FLOPs, params, latency, memory)
    python scripts/benchmark.py \
        --configs configs/bottle_segformer.yaml configs/bottle_hrnet_ocr.yaml \
        --output-dir benchmark_results
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import build_model, load_config
from router.classifier import MVTecRouter, MVTEC_CATEGORIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark segmentation models and router for computational cost"
    )
    parser.add_argument(
        "--configs", nargs="+", required=True,
        help="Paths to model YAML config files"
    )
    parser.add_argument(
        "--checkpoints", nargs="*", default=None,
        help="Paths to model checkpoints (paired with --configs). "
             "Omit to benchmark with random weights."
    )
    parser.add_argument(
        "--include-router", action="store_true",
        help="Also benchmark the MobileNetV3 router"
    )
    parser.add_argument(
        "--router-checkpoint", type=str, default=None,
        help="Path to router checkpoint (optional)"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: auto, cuda, cpu (default: auto)"
    )
    parser.add_argument(
        "--input-size", nargs=2, type=int, default=[512, 512],
        help="Input H W for segmentation models (default: 512 512)"
    )
    parser.add_argument(
        "--num-runs", type=int, default=100,
        help="Number of timed forward passes (default: 100)"
    )
    parser.add_argument(
        "--warmup-runs", type=int, default=10,
        help="Number of warmup forward passes (default: 10)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="benchmark_results",
        help="Directory for output JSON (default: benchmark_results)"
    )
    return parser.parse_args()


def count_parameters(model: torch.nn.Module) -> dict:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def measure_flops(model: torch.nn.Module, dummy_input: torch.Tensor) -> float | None:
    """Measure FLOPs using thop. Returns GFLOPs or None if thop unavailable."""
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
        return flops / 1e9  # GFLOPs
    except ImportError:
        print("  [warning] thop not installed — skipping FLOPs measurement")
        return None
    except Exception as e:
        print(f"  [warning] FLOPs measurement failed: {e}")
        return None


def measure_latency_cuda(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    num_runs: int,
    warmup_runs: int,
) -> dict:
    """Measure inference latency using CUDA events."""
    # Warmup
    for _ in range(warmup_runs):
        with torch.no_grad():
            model(dummy_input)
    torch.cuda.synchronize()

    # Timed runs
    timings = []
    for _ in range(num_runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            model(dummy_input)
        end.record()
        torch.cuda.synchronize()
        timings.append(start.elapsed_time(end))  # ms

    arr = np.array(timings)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def measure_latency_cpu(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    num_runs: int,
    warmup_runs: int,
) -> dict:
    """Measure inference latency using time.perf_counter (for CPU)."""
    # Warmup
    for _ in range(warmup_runs):
        with torch.no_grad():
            model(dummy_input)

    # Timed runs
    timings = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(dummy_input)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000)  # ms

    arr = np.array(timings)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def measure_latency(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    num_runs: int,
    warmup_runs: int,
    use_cuda: bool,
) -> dict:
    if use_cuda:
        return measure_latency_cuda(model, dummy_input, num_runs, warmup_runs)
    return measure_latency_cpu(model, dummy_input, num_runs, warmup_runs)


def measure_peak_memory(
    model: torch.nn.Module, dummy_input: torch.Tensor
) -> float | None:
    """Measure peak GPU memory during a forward pass. Returns MB or None if CPU."""
    if not dummy_input.is_cuda:
        return None
    torch.cuda.reset_peak_memory_stats(dummy_input.device)
    with torch.no_grad():
        model(dummy_input)
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated(dummy_input.device)
    return peak_bytes / (1024 ** 2)  # MB


def benchmark_segmentation_model(
    config_path: str,
    checkpoint_path: str | None,
    device: torch.device,
    input_size: tuple[int, int],
    num_runs: int,
    warmup_runs: int,
) -> dict:
    """Benchmark a single segmentation model."""
    config = load_config(config_path)
    model_config = config["model"]

    # Build model
    model = build_model(model_config)

    # Load checkpoint if provided
    if checkpoint_path and Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        ckpt_size_mb = os.path.getsize(checkpoint_path) / 1e6
    else:
        ckpt_size_mb = None

    model = model.to(device)
    model.eval()

    model_name = model.name
    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name}")
    print(f"{'='*60}")

    # Dummy input
    dummy = torch.randn(1, 3, input_size[0], input_size[1], device=device)

    # Parameters
    params = count_parameters(model)
    print(f"  Parameters: {params['total']:,} total, {params['trainable']:,} trainable")

    # FLOPs
    gflops = measure_flops(model, dummy)
    if gflops is not None:
        print(f"  GFLOPs: {gflops:.2f}")

    # Peak memory
    peak_mem = measure_peak_memory(model, dummy)
    if peak_mem is not None:
        print(f"  Peak GPU memory: {peak_mem:.1f} MB")

    # Latency
    use_cuda = dummy.is_cuda
    latency = measure_latency(model, dummy, num_runs, warmup_runs, use_cuda)
    throughput = 1000.0 / latency["mean"] if latency["mean"] > 0 else 0
    print(f"  Latency: {latency['mean']:.2f} +/- {latency['std']:.2f} ms")
    print(f"  Throughput: {throughput:.1f} img/s")

    result = {
        "config": config_path,
        "checkpoint": checkpoint_path,
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "checkpoint_size_mb": ckpt_size_mb,
        "gflops": gflops,
        "latency_ms": latency,
        "throughput_fps": round(throughput, 2),
        "peak_memory_mb": round(peak_mem, 1) if peak_mem is not None else None,
    }

    # Cleanup
    model.cpu()
    del model, dummy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model_name, result


def benchmark_router(
    checkpoint_path: str | None,
    device: torch.device,
    num_runs: int,
    warmup_runs: int,
) -> dict:
    """Benchmark the MobileNetV3 router."""
    model = MVTecRouter(num_classes=len(MVTEC_CATEGORIES), pretrained=False)

    if checkpoint_path and Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        ckpt_size_mb = os.path.getsize(checkpoint_path) / 1e6
    else:
        ckpt_size_mb = None

    model = model.to(device)
    model.eval()

    model_name = "Router (MobileNetV3-Small)"
    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name}")
    print(f"{'='*60}")

    # Router uses 224x224 input
    dummy = torch.randn(1, 3, 224, 224, device=device)

    params = count_parameters(model)
    print(f"  Parameters: {params['total']:,} total, {params['trainable']:,} trainable")

    gflops = measure_flops(model, dummy)
    if gflops is not None:
        print(f"  GFLOPs: {gflops:.2f}")

    peak_mem = measure_peak_memory(model, dummy)
    if peak_mem is not None:
        print(f"  Peak GPU memory: {peak_mem:.1f} MB")

    use_cuda = dummy.is_cuda
    latency = measure_latency(model, dummy, num_runs, warmup_runs, use_cuda)
    throughput = 1000.0 / latency["mean"] if latency["mean"] > 0 else 0
    print(f"  Latency: {latency['mean']:.2f} +/- {latency['std']:.2f} ms")
    print(f"  Throughput: {throughput:.1f} img/s")

    result = {
        "config": None,
        "checkpoint": checkpoint_path,
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "checkpoint_size_mb": ckpt_size_mb,
        "gflops": gflops,
        "latency_ms": latency,
        "throughput_fps": round(throughput, 2),
        "peak_memory_mb": round(peak_mem, 1) if peak_mem is not None else None,
    }

    model.cpu()
    del model, dummy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model_name, result


def print_comparison(results: dict[str, dict]) -> None:
    """Print a formatted comparison table to stdout."""
    models = list(results.keys())
    if not models:
        return

    # Header
    col_w = 22
    name_w = max(len(m) for m in models) + 2
    header = f"{'Model':<{name_w}}"
    metrics = [
        ("Params (M)", lambda r: f"{r['params_total']/1e6:.1f}"),
        ("GFLOPs", lambda r: f"{r['gflops']:.2f}" if r["gflops"] else "N/A"),
        ("Latency (ms)", lambda r: f"{r['latency_ms']['mean']:.2f}"),
        ("Throughput", lambda r: f"{r['throughput_fps']:.1f} img/s"),
        ("Peak Mem (MB)", lambda r: f"{r['peak_memory_mb']:.0f}" if r["peak_memory_mb"] else "N/A"),
        ("Ckpt (MB)", lambda r: f"{r['checkpoint_size_mb']:.1f}" if r["checkpoint_size_mb"] else "N/A"),
    ]

    for name, _ in metrics:
        header += f"  {name:>{col_w}}"

    print(f"\n{'='*(name_w + len(metrics)*(col_w+2))}")
    print("BENCHMARK COMPARISON")
    print(f"{'='*(name_w + len(metrics)*(col_w+2))}")
    print(header)
    print("-" * len(header))

    for model_name in models:
        r = results[model_name]
        row = f"{model_name:<{name_w}}"
        for _, fmt_fn in metrics:
            row += f"  {fmt_fn(r):>{col_w}}"
        print(row)

    print(f"{'='*(name_w + len(metrics)*(col_w+2))}")


def main():
    args = parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    use_cuda = device.type == "cuda"
    input_size = tuple(args.input_size)

    # Validate args
    checkpoints = args.checkpoints or [None] * len(args.configs)
    if len(checkpoints) != len(args.configs):
        print("Error: --configs and --checkpoints must have the same number of entries")
        sys.exit(1)

    # Benchmark segmentation models
    all_results = {}
    for config_path, ckpt_path in zip(args.configs, checkpoints):
        name, result = benchmark_segmentation_model(
            config_path=config_path,
            checkpoint_path=ckpt_path,
            device=device,
            input_size=input_size,
            num_runs=args.num_runs,
            warmup_runs=args.warmup_runs,
        )
        all_results[name] = result

    # Benchmark router
    if args.include_router:
        name, result = benchmark_router(
            checkpoint_path=args.router_checkpoint,
            device=device,
            num_runs=args.num_runs,
            warmup_runs=args.warmup_runs,
        )
        all_results[name] = result

    # Print comparison table
    print_comparison(all_results)

    # Save JSON
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "timestamp": datetime.now().isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if use_cuda else None,
        "input_size": list(input_size),
        "num_runs": args.num_runs,
        "warmup_runs": args.warmup_runs,
        "models": all_results,
    }

    output_path = output_dir / "benchmark_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
