"""PyTorch Dataset for sharded .npz dual-modal piston phase retrieval data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.metrics import rel_to_sincos


class DualModalPhaseDataset(Dataset):
    """Loads sharded ``*.npz`` files for a split or a single ``.npz`` file.

    Each item returns:
        image:         [1, 128, 128] float32 tensor
        cmd:           [15] float32 tensor (relative phase commands in rad)
        target_sincos: [30] float32 tensor (interleaved sin/cos of true relative phase)
        phase:         [15] float32 tensor (true relative phase in rad)
        d_over_r0:     scalar float32 tensor
        sample_id:     scalar int64 tensor
    """

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        path = Path(path)
        if path.is_file():
            shard_paths = [path]
        elif path.is_dir():
            shard_paths = sorted(path.glob("*.npz"))
        else:
            raise FileNotFoundError(f"Dataset path not found: {path}")

        if not shard_paths:
            raise FileNotFoundError(f"No .npz shard files found in {path}")

        sample_ids, images, cmds, phases, d_over_r0s = [], [], [], [], []
        for sp in shard_paths:
            with np.load(sp) as z:
                sample_ids.append(z["sample_id"])
                images.append(z["image"])
                cmds.append(z["cmd"])
                phases.append(z["phase"])
                d_over_r0s.append(z["D_over_r0"])

        self.sample_id = torch.from_numpy(np.ascontiguousarray(np.concatenate(sample_ids))).long()
        self.images = torch.from_numpy(np.ascontiguousarray(np.concatenate(images))).float().unsqueeze(1)
        self.cmd = torch.from_numpy(np.ascontiguousarray(np.concatenate(cmds))).float()
        self.phase = torch.from_numpy(np.ascontiguousarray(np.concatenate(phases))).float()
        self.target_sincos = rel_to_sincos(self.phase)
        self.d_over_r0 = torch.from_numpy(np.ascontiguousarray(np.concatenate(d_over_r0s))).float()

    def __len__(self) -> int:
        return int(self.sample_id.shape[0])

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.images[idx],
            self.cmd[idx],
            self.target_sincos[idx],
            self.phase[idx],
            self.d_over_r0[idx],
            self.sample_id[idx],
        )
