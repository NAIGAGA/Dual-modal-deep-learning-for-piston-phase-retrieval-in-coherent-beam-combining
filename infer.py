"""Evaluate or run inference with a trained dual-modal piston phase retrieval checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models import build_model
from utils.dataset import DualModalPhaseDataset
from utils.metrics import compute_metrics, sincos_to_piston


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to trained best.pt checkpoint")
    p.add_argument("--config", type=Path, default=None, help="Optional YAML config (otherwise read from checkpoint)")
    p.add_argument("--data-dir", type=Path, default=Path("data/dataset"), help="Dataset root containing splits")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--input-npz", type=Path, default=None, help="Optional single .npz file instead of --data-dir/--split")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save-preds", type=Path, default=None, help="Optional path to save predictions (.npz)")
    p.add_argument("--output-json", type=Path, default=None, help="Optional path to save evaluation metrics (.json)")
    p.add_argument("--benchmark-latency", action="store_true", help="Benchmark batch-size-1 inference latency")
    return p.parse_args()


def load_config_and_state(
    ckpt_path: Path, config_path: Path | None, device: torch.device
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and ("model_state_dict" in ckpt or "model" in ckpt):
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"]
        cfg = ckpt.get("config")
    else:
        state = ckpt
        cfg = None

    if config_path is not None:
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError("Config not found inside checkpoint; please provide --config")
    return cfg, state


@torch.inference_mode()
def benchmark_single_frame_latency(
    model: torch.nn.Module, device: torch.device, in_channels: int, n_elements: int, runs: int = 200
) -> dict[str, float]:
    model.eval()
    img = torch.randn(1, in_channels, 128, 128, device=device)
    cmd = torch.zeros(1, n_elements - 1, device=device)
    for _ in range(20):
        _ = model(img, cmd)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(img, cmd)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {"median_ms": float(np.median(arr)), "mean_ms": float(np.mean(arr))}


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    cfg, state = load_config_and_state(args.checkpoint, args.config, device)

    in_channels = int(cfg["array"].get("in_channels", 1))
    n_elements = int(cfg["array"].get("n_elements", 16))
    model = build_model(cfg["model"], in_channels=in_channels, n_elements=n_elements).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    ds_path = args.input_npz if args.input_npz is not None else (args.data_dir / args.split)
    dataset = DualModalPhaseDataset(ds_path)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    preds, trues, cmds, d_levels, sample_ids = [], [], [], [], []
    for images, cmd, _, phase, d_over_r0, sid in loader:
        images = images.to(device, non_blocking=True)
        cmd_dev = cmd.to(device, non_blocking=True)
        pred_phi = sincos_to_piston(model(images, cmd_dev)).cpu()
        preds.append(pred_phi)
        trues.append(phase)
        cmds.append(cmd)
        d_levels.append(d_over_r0)
        sample_ids.append(sid)

    pred_all = torch.cat(preds, dim=0)
    true_all = torch.cat(trues, dim=0)
    cmd_all = torch.cat(cmds, dim=0)
    d_all = torch.cat(d_levels, dim=0)
    sid_all = torch.cat(sample_ids, dim=0)

    metrics = compute_metrics(pred_all, true_all, n_elements=n_elements, d_over_r0=d_all)
    metrics["model_type"] = cfg["model"]["type"]
    metrics["num_params"] = sum(p.numel() for p in model.parameters())

    if args.benchmark_latency:
        metrics["latency_bs1"] = benchmark_single_frame_latency(model, device, in_channels, n_elements)

    print(json.dumps(metrics, indent=2))

    if args.save_preds is not None:
        args.save_preds.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_preds,
            sample_id=sid_all.numpy(),
            pred_phase=pred_all.numpy(),
            true_phase=true_all.numpy(),
            cmd=cmd_all.numpy(),
            D_over_r0=d_all.numpy(),
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
