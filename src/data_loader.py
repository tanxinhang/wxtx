"""
Data loading: memory-mapped channel data + PyTorch Dataset.

Supports:
  - Memory-mapped loading of large .npy files
  - On-the-fly angle-delay transform via ChannelPCA
  - Spatial block validation split (avoids overfitting from spatial proximity)
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional
import os

from config import (
    TRAIN_CHANNEL_PATH, TRAIN_POS_PATH, TEST_POS_PATH,
    VAL_RATIO, SPATIAL_GRID_RES, BATCH_SIZE, NUM_WORKERS, DEVICE, EPS,
    BS_POS,
)
from features import compute_all_features
from channel_preproc import ChannelPCA


def load_train_data(
    channel_path: str = TRAIN_CHANNEL_PATH,
    pos_path: str = TRAIN_POS_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load training data with memory mapping.

    Returns:
        H: (P, 256, 4, 192) complex64 memmap
        pos: (P, 3) float64
    """
    print(f"[Data] Loading training channel from {channel_path} ...")
    H = np.load(channel_path, mmap_mode="r")
    print(f"[Data] Channel shape: {H.shape}, dtype: {H.dtype}")

    print(f"[Data] Loading training positions from {pos_path} ...")
    pos = np.load(pos_path)
    print(f"[Data] Positions shape: {pos.shape}, dtype: {pos.dtype}")

    return H, pos


def load_test_positions(
    pos_path: str = TEST_POS_PATH,
) -> np.ndarray:
    """Load test positions."""
    print(f"[Data] Loading test positions from {pos_path} ...")
    pos = np.load(pos_path)
    print(f"[Data] Test positions shape: {pos.shape}, dtype: {pos.dtype}")
    return pos


def spatial_block_split(
    positions: np.ndarray,
    val_ratio: float = VAL_RATIO,
    grid_res: int = SPATIAL_GRID_RES,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split indices into train/val based on spatial grid blocks.

    This prevents validation points from being immediate neighbors of training
    points, giving a more honest estimate of generalization.

    Args:
        positions: (P, 3) position array
        val_ratio: fraction for validation
        grid_res: number of grid divisions per dimension
        seed: random seed

    Returns:
        train_idx, val_idx: index arrays
    """
    P = positions.shape[0]
    rng = np.random.RandomState(seed)

    # Discretize positions into grid cells
    pos_min = positions.min(axis=0)
    pos_max = positions.max(axis=0)
    # Add small epsilon to max to include boundary points
    pos_range = pos_max - pos_min + 1e-6

    grid_indices = np.floor(
        (positions - pos_min) / pos_range * grid_res
    ).astype(int)
    grid_indices = np.clip(grid_indices, 0, grid_res - 1)

    # Unique cell ID per point
    cell_ids = (
        grid_indices[:, 0] * grid_res * grid_res
        + grid_indices[:, 1] * grid_res
        + grid_indices[:, 2]
    )

    unique_cells = np.unique(cell_ids)
    n_cells = len(unique_cells)
    n_val_cells = max(1, int(n_cells * val_ratio))

    # Shuffle cells and assign to train/val
    rng.shuffle(unique_cells)
    val_cells = set(unique_cells[:n_val_cells])

    val_idx = np.where(np.isin(cell_ids, list(val_cells)))[0]
    train_idx = np.where(~np.isin(cell_ids, list(val_cells)))[0]

    print(
        f"[Data] Spatial split: {n_cells} cells → "
        f"{n_cells - n_val_cells} train cells ({len(train_idx)} pts), "
        f"{n_val_cells} val cells ({len(val_idx)} pts)"
    )
    return train_idx, val_idx


class ChannelDataset(Dataset):
    """
    PyTorch Dataset for channel prediction.

    If z_all and log_power_all are provided (pre-computed), uses them directly.
    Otherwise, computes features and raw channel on-the-fly.
    """

    def __init__(
        self,
        H: np.ndarray,
        positions: np.ndarray,
        indices: np.ndarray,
        pca: Optional[ChannelPCA] = None,
        z_all: Optional[np.ndarray] = None,
        log_power_all: Optional[np.ndarray] = None,
    ):
        """
        Args:
            H: (P, 256, 4, 192) complex channel array
            positions: (P, 3) positions
            indices: indices into H/positions for this split
            pca: optional ChannelPCA (used only if z_all not provided)
            z_all: (P, K//2) pre-computed complex latent vectors
            log_power_all: (P,) pre-computed log-power values
        """
        self.H = H
        self.positions = positions
        self.indices = indices
        self.pca = pca
        self.z_all = z_all
        self.log_power_all = log_power_all
        self._use_precomputed = z_all is not None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        i = self.indices[idx]

        # Position → features
        pos = torch.tensor(self.positions[i], dtype=torch.float32)
        feats = compute_all_features(pos.unsqueeze(0)).squeeze(0)  # (INPUT_DIM,)

        # Channel (from memmap)
        H_i = np.array(self.H[i])
        H_i = torch.from_numpy(H_i.astype(np.complex64))  # (256, 4, 192)

        result = {
            "features": feats,
            "H": H_i,
            "pos": pos,
        }

        if self._use_precomputed:
            result["z_target"] = torch.from_numpy(self.z_all[i])
            result["log_power_target"] = torch.tensor(
                self.log_power_all[i], dtype=torch.float32
            )
        elif self.pca is not None:
            # On-the-fly encode (slower; for small datasets or debugging)
            H_np = H_i.numpy()[np.newaxis, ...]
            z, log_power = self.pca.encode(H_np)
            result["z_target"] = torch.from_numpy(z[0])
            result["log_power_target"] = torch.tensor(log_power[0], dtype=torch.float32)

        return result


def create_dataloaders(
    H: np.ndarray,
    positions: np.ndarray,
    pca: Optional[ChannelPCA] = None,
    batch_size: int = BATCH_SIZE,
    val_ratio: float = VAL_RATIO,
    num_workers: int = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    """
    Create train and validation DataLoaders with spatial split.

    If PCA is provided, pre-computes z and log_power for all samples
    to avoid repeated encoding during training.

    Returns:
        train_loader, val_loader, train_idx, val_idx
    """
    train_idx, val_idx = spatial_block_split(positions, val_ratio=val_ratio)

    # Pre-compute PCA encodings for all samples (do once, reuse across epochs)
    z_all = None
    log_power_all = None
    if pca is not None:
        print("[Data] Pre-computing PCA encodings for all training samples...")
        # Process in batches to manage memory
        P = H.shape[0]
        z_list, lp_list = [], []
        batch_size_pca = 500
        for start in range(0, P, batch_size_pca):
            end = min(start + batch_size_pca, P)
            H_batch = np.array(H[start:end]).astype(np.complex64)
            z_batch, lp_batch = pca.encode(H_batch)
            z_list.append(z_batch)
            lp_list.append(lp_batch)
        z_all = np.concatenate(z_list, axis=0)
        log_power_all = np.concatenate(lp_list, axis=0)
        print(f"[Data] Pre-computed: z {z_all.shape}, log_power {log_power_all.shape}")

    train_dataset = ChannelDataset(
        H, positions, train_idx,
        z_all=z_all, log_power_all=log_power_all,
    )
    val_dataset = ChannelDataset(
        H, positions, val_idx,
        z_all=z_all, log_power_all=log_power_all,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(DEVICE == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE == "cuda"),
        drop_last=False,
    )

    print(f"[Data] Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    return train_loader, val_loader, train_idx, val_idx
