"""Train a dual-modal piston phase retrieval model (BCA-ViT, DM-ViT, or DM-ResNet)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from models import build_model
from utils.dataset import DualModalPhaseDataset
from utils.losses import build_loss
from utils.metrics import compute_metrics, sincos_to_piston


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to model YAML config")
    p.add_argument("--data-dir", type=Path, default=Path("data/dataset"), help="Dataset root containing train/val/test")
    p.add_argument("--output-dir", type=Path, default=None, help="Directory to save best.pt and metrics.json")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--loss", choices=("mse_sincos_twin", "mse_sincos"), default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None, help="e.g. cuda, cuda:0, cpu")
    p.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_ctx(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn,
    device: torch.device,
    n_elements: int,
    amp: str = "none",
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_total = 0
    preds, trues, d_levels = [], [], []

    for images, cmd, target_sc, phase, d_over_r0, _ in loader:
        images = images.to(device, non_blocking=True)
        cmd = cmd.to(device, non_blocking=True)
        target_sc = target_sc.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            out = model(images, cmd)
        out_f = out.float()
        bs = images.shape[0]
        total_loss += float(loss_fn(out_f, target_sc).item()) * bs
        n_total += bs
        preds.append(sincos_to_piston(out_f).cpu())
        trues.append(phase)
        d_levels.append(d_over_r0)

    pred_phi = torch.cat(preds, dim=0)
    true_phi = torch.cat(trues, dim=0)
    d_all = torch.cat(d_levels, dim=0)
    metrics = compute_metrics(pred_phi, true_phi, n_elements=n_elements, d_over_r0=d_all)
    metrics["loss"] = total_loss / max(n_total, 1)
    return metrics


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    cfg = copy.deepcopy(cfg)
    tcfg = cfg["train"]
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg["batch_size"] = args.batch_size
    if args.lr is not None:
        tcfg["lr"] = args.lr
    if args.weight_decay is not None:
        tcfg["weight_decay"] = args.weight_decay
    if args.loss is not None:
        tcfg["loss"] = args.loss
    if args.seed is not None:
        tcfg["seed"] = args.seed

    seed = int(tcfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)

    model_type = cfg["model"]["type"]
    output_dir = args.output_dir or Path("outputs") / model_type
    output_dir.mkdir(parents=True, exist_ok=True)

    in_channels = int(cfg["array"].get("in_channels", 1))
    n_elements = int(cfg["array"].get("n_elements", 16))
    model = build_model(cfg["model"], in_channels=in_channels, n_elements=n_elements).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_ds = DualModalPhaseDataset(args.data_dir / "train")
    val_ds = DualModalPhaseDataset(args.data_dir / "val")
    test_path = args.data_dir / "test"
    test_ds = DualModalPhaseDataset(test_path) if test_path.exists() else None

    batch_size = int(tcfg["batch_size"])
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem
    )
    test_loader = (
        DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem
        )
        if test_ds is not None
        else None
    )

    loss_fn = build_loss(tcfg["loss"], n_elements=n_elements)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )

    epochs = int(tcfg["epochs"])
    warmup_epochs = min(int(tcfg.get("warmup_epochs", 5)), max(epochs - 1, 0))
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = LinearLR(optimizer, start_factor=1.0 / warmup_epochs, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=float(tcfg["lr"]) * 0.01
        )
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=float(tcfg["lr"]) * 0.01)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp == "fp16"))
    val_metric_key = str(tcfg.get("val_metric", "twin_aware_rmse"))
    patience = int(tcfg.get("early_stop_patience", 20))

    best_val = math.inf
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    ckpt_path = output_dir / "best.pt"

    with (output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(
        f"Training {model_type} ({n_params:,} params) on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, epochs={epochs}, bs={batch_size}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0

        for images, cmd, target_sc, _, _, _ in train_loader:
            images = images.to(device, non_blocking=True)
            cmd = cmd.to(device, non_blocking=True)
            target_sc = target_sc.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device, args.amp):
                pred = model(images, cmd)
                loss = loss_fn(pred.float(), target_sc)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = images.shape[0]
            train_loss_sum += float(loss.item()) * bs
            n_train += bs

        scheduler.step()
        train_loss = train_loss_sum / max(n_train, 1)
        val_metrics = evaluate_split(model, val_loader, loss_fn, device, n_elements, amp=args.amp)
        score = float(val_metrics[val_metric_key])

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_circular_rmse": val_metrics["circular_rmse"],
            "val_twin_aware_rmse": val_metrics["twin_aware_rmse"],
            "val_twin_mode_fraction": val_metrics["twin_mode_fraction"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs} | train_loss={train_loss:.5f} | "
            f"val_twin_rmse={val_metrics['twin_aware_rmse']:.4f} | "
            f"val_circ_rmse={val_metrics['circular_rmse']:.4f} | "
            f"twin_frac={val_metrics['twin_mode_fraction']:.4f}",
            flush=True,
        )

        if score < best_val:
            best_val = score
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "best_val_metric": best_val,
                    "val_metric_name": val_metric_key,
                    "num_params": n_params,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    summary: dict[str, Any] = {
        "model_type": model_type,
        "num_params": n_params,
        "best_epoch": best_epoch,
        "val_metric_name": val_metric_key,
        "best_val_metric": best_val,
        "epochs_run": len(history),
        "history": history,
    }

    if test_loader is not None and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate_split(model, test_loader, loss_fn, device, n_elements, amp=args.amp)
        summary["test"] = test_metrics
        print(
            f"Test (best epoch {best_epoch}) | circ_rmse={test_metrics['circular_rmse']:.4f} | "
            f"twin_rmse={test_metrics['twin_aware_rmse']:.4f} | "
            f"twin_frac={test_metrics['twin_mode_fraction']:.4f}",
            flush=True,
        )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
