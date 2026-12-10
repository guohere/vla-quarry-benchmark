"""Export QuarryBEVFusionNet (batch=1) to ONNX & TensorRT FP16 and benchmark edge latency.

Benchmarks real-time inference performance across available backends:
1. PyTorch FP32 (eager)
2. PyTorch FP16 (CUDA AMP, when GPU available)
3. ONNX Runtime (CUDAExecutionProvider / CPUExecutionProvider)
4. TensorRT FP16 (via ``tensorrt`` Python API or ONNX Runtime ``TensorrtExecutionProvider``)

Verifies numerical parity (max absolute diff & 3D occupancy agreement %) between PyTorch
and exported ONNX/TensorRT engines.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.perception.bev_fusion import FUSION_MODES, QuarryBEVFusionNet
from src.perception.pillarizer import LIDAR_PILLAR_CHANNELS, RADAR_PILLAR_CHANNELS

ONNX_INPUT_NAMES: Tuple[str, ...] = (
    "overhead_rgb",
    "cabin_rgb",
    "overhead_grid",
    "overhead_valid",
    "cabin_grid",
    "cabin_valid",
    "lidar_bev",
    "radar_bev",
)
ONNX_OUTPUT_NAMES: Tuple[str, ...] = (
    "occ_logits",
    "heatmap_logits",
    "box_reg",
    "reliability",
)


def make_dummy_inputs(
    device: torch.device, dtype: torch.dtype = torch.float32
) -> Tuple[torch.Tensor, ...]:
    """Create static batch=1 dummy tensors matching QuarryBEVFusionNet's exact input contract."""
    return (
        torch.rand(1, 3, 256, 256, device=device, dtype=dtype),
        torch.rand(1, 3, 256, 256, device=device, dtype=dtype),
        torch.rand(1, 8, 64, 64, 2, device=device, dtype=dtype) * 2.0 - 1.0,
        torch.ones(1, 8, 64, 64, device=device, dtype=dtype),
        torch.rand(1, 8, 64, 64, 2, device=device, dtype=dtype) * 2.0 - 1.0,
        torch.ones(1, 8, 64, 64, device=device, dtype=dtype),
        torch.rand(1, LIDAR_PILLAR_CHANNELS, 64, 64, device=device, dtype=dtype),
        torch.rand(1, RADAR_PILLAR_CHANNELS, 64, 64, device=device, dtype=dtype),
    )


def export_to_onnx(
    model: QuarryBEVFusionNet,
    onnx_path: Path | str,
    opset: int = 17,
) -> Path:
    """Export static batch=1 QuarryBEVFusionNet to ONNX."""
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu().float()
    dummy = make_dummy_inputs(torch.device("cpu"), torch.float32)

    export_kwargs: Dict[str, Any] = {
        "input_names": list(ONNX_INPUT_NAMES),
        "output_names": list(ONNX_OUTPUT_NAMES),
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # PyTorch 2.9+ defaults to dynamo exporter which requires onnxscript; keep legacy TorchScript fallback
    try:
        torch.onnx.export(model_cpu, dummy, str(out), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out), **export_kwargs)
    return out


def _summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / max(mean_ms, 1e-6)),
    }


@torch.no_grad()
def benchmark_pytorch(
    model: QuarryBEVFusionNet,
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 10,
    iters: int = 50,
) -> Tuple[Dict[str, float], Tuple[np.ndarray, ...]]:
    """Measure PyTorch batch=1 latency and return reference numpy outputs."""
    model = model.to(device).eval()
    inputs = make_dummy_inputs(device, torch.float32)

    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            _ = model(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    lats: List[float] = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            last_out = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)

    ref_np = tuple(o.float().cpu().numpy() for o in last_out)
    return _summarize_latencies(lats), ref_np


def benchmark_onnxruntime(
    onnx_path: Path,
    ref_inputs_np: Dict[str, np.ndarray],
    ref_outputs_np: Tuple[np.ndarray, ...],
    providers: List[Any],
    warmup: int = 10,
    iters: int = 50,
) -> Optional[Dict[str, Any]]:
    """Benchmark ONNX Runtime with the requested execution provider(s) & verify parity."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    avail = set(ort.get_available_providers())
    first_ep = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if first_ep not in avail:
        return None

    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active_inputs = {inp.name: ref_inputs_np[inp.name] for inp in sess.get_inputs()}
    for _ in range(warmup):
        _ = sess.run(list(ONNX_OUTPUT_NAMES), active_inputs)

    lats: List[float] = []
    out = None
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(list(ONNX_OUTPUT_NAMES), active_inputs)
        lats.append((time.perf_counter() - t0) * 1000.0)

    metrics = _summarize_latencies(lats)
    occ_diff = float(np.max(np.abs(out[0] - ref_outputs_np[0])))
    occ_agree = float(
        (np.argmax(out[0], axis=1) == np.argmax(ref_outputs_np[0], axis=1)).mean() * 100.0
    )
    metrics["max_abs_diff_occ"] = occ_diff
    metrics["occ_voxel_agreement_pct"] = occ_agree
    metrics["provider"] = first_ep
    return metrics


def benchmark_tensorrt_native(
    onnx_path: Path,
    ref_inputs_np: Dict[str, np.ndarray],
    ref_outputs_np: Tuple[np.ndarray, ...],
    fp16: bool = True,
    warmup: int = 15,
    iters: int = 100,
) -> Optional[Dict[str, Any]]:
    """Build & benchmark a native TensorRT engine (FP16/FP32) if ``tensorrt`` + CUDA exist."""
    if not torch.cuda.is_available():
        return None
    try:
        import tensorrt as trt
    except ImportError:
        return None

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 10+ removed EXPLICIT_BATCH (explicit batch is always enabled via flags=0)
    net_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
        else 0
    )
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GiB
    if fp16 and getattr(builder, "platform_has_fast_fp16", True) and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return None

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()

    # Allocate PyTorch CUDA buffers only for active inputs in the exported TRT engine
    gpu_tensors: Dict[str, torch.Tensor] = {}
    engine_tensors = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    for name in ONNX_INPUT_NAMES:
        if name not in engine_tensors:
            continue
        t = torch.from_numpy(ref_inputs_np[name]).cuda().contiguous()
        gpu_tensors[name] = t
        context.set_tensor_address(name, int(t.data_ptr()))

    for name in ONNX_OUTPUT_NAMES:
        shape = tuple(int(d) for d in context.get_tensor_shape(name))
        t = torch.empty(shape, dtype=torch.float32, device="cuda")
        gpu_tensors[name] = t
        context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    torch.cuda.synchronize()

    lats: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)

    out_occ = gpu_tensors["occ_logits"].cpu().numpy()
    metrics = _summarize_latencies(lats)
    metrics["max_abs_diff_occ"] = float(np.max(np.abs(out_occ - ref_outputs_np[0])))
    metrics["occ_voxel_agreement_pct"] = float(
        (np.argmax(out_occ, axis=1) == np.argmax(ref_outputs_np[0], axis=1)).mean() * 100.0
    )
    metrics["provider"] = "TensorRT_FP16" if fp16 else "TensorRT_FP32"
    return metrics


def run_edge_benchmark(
    checkpoint_path: Optional[Path] = None,
    mode: str = "gated_fusion",
    output_dir: Path = Path("outputs/perception/edge"),
    warmup: int = 10,
    iters: int = 50,
) -> Dict[str, Any]:
    """Export model to ONNX and benchmark all available edge runtimes (batch=1)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        mode = str(ckpt.get("mode", mode))
        ego_only = bool(ckpt.get("ego_camera_only", False))
        model = QuarryBEVFusionNet(mode=mode, ego_camera_only=ego_only)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = QuarryBEVFusionNet(mode=mode)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    onnx_path = export_to_onnx(model, out_dir / f"bev_{mode}.onnx")

    # Fixed deterministic reference inputs for exact parity verification
    torch.manual_seed(0)
    ref_inputs_t = make_dummy_inputs(device, torch.float32)
    ref_inputs_np = {
        name: tensor.cpu().numpy() for name, tensor in zip(ONNX_INPUT_NAMES, ref_inputs_t)
    }

    report: Dict[str, Any] = {
        "mode": mode,
        "device": str(device),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "onnx_size_mb": float(onnx_path.stat().st_size / (1024 * 1024)),
        "backends": {},
    }

    # 1. PyTorch FP32
    pt32_lat, ref_out = benchmark_pytorch(
        model, device, use_fp16=False, warmup=warmup, iters=iters
    )
    # Recompute exact ref_out on ref_inputs_t for strict parity
    model.to(device).eval()
    with torch.no_grad():
        exact_ref = tuple(o.float().cpu().numpy() for o in model(*ref_inputs_t))
    report["backends"]["pytorch_fp32"] = pt32_lat

    # 2. PyTorch FP16 (CUDA only)
    if device.type == "cuda":
        pt16_lat, _ = benchmark_pytorch(
            model, device, use_fp16=True, warmup=warmup, iters=iters
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out16 = model(*ref_inputs_t)[0].float().cpu().numpy()
        pt16_lat["occ_voxel_agreement_pct"] = float(
            (np.argmax(out16, axis=1) == np.argmax(exact_ref[0], axis=1)).mean() * 100.0
        )
        report["backends"]["pytorch_fp16"] = pt16_lat

    # 3. ONNX Runtime (CUDA or CPU)
    ort_ep = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
    ort_res = benchmark_onnxruntime(
        onnx_path, ref_inputs_np, exact_ref, providers=ort_ep, warmup=warmup, iters=iters
    )
    if ort_res is not None:
        key = "onnxruntime_cuda" if device.type == "cuda" else "onnxruntime_cpu"
        report["backends"][key] = ort_res

    # 4. TensorRT FP16 (native TRT first, fallback to ORT TensorrtExecutionProvider)
    trt_res = benchmark_tensorrt_native(
        onnx_path, ref_inputs_np, exact_ref, fp16=True, warmup=warmup, iters=iters
    )
    if trt_res is None and device.type == "cuda":
        trt_res = benchmark_onnxruntime(
            onnx_path,
            ref_inputs_np,
            exact_ref,
            providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider"],
            warmup=warmup,
            iters=iters,
        )
    if trt_res is not None:
        report["backends"]["tensorrt_fp16"] = trt_res

    (out_dir / "edge_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export QuarryBEVFusionNet to ONNX/TRT and benchmark.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--mode", type=str, default="gated_fusion", choices=list(FUSION_MODES))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/perception/edge"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    report = run_edge_benchmark(
        checkpoint_path=args.checkpoint,
        mode=args.mode,
        output_dir=args.output_dir,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
