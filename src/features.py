"""
Input feature engineering: geometric features + Fourier features.

For each user position x (relative to BS at bs_pos), compute:
  - Geometric: dx, dy, dz, d_3d, d_xy, sin(φ), cos(φ), sin(θ), cos(θ)  [9 dims]
  - Fourier: sin/cos(2^k π x_j) for k=0..L-1, j=0,1,2               [3*2*L dims]
"""
import torch
import numpy as np
from typing import Tuple
from config import FOURIER_LEVELS, GEO_FEAT_DIM, INPUT_DIM, BS_POS, DEVICE


def compute_geometric_features(
    pos: torch.Tensor, bs_pos: Tuple[float, float, float] = BS_POS
) -> torch.Tensor:
    """
    Compute geometric features from user positions relative to BS.

    Args:
        pos: (..., 3) tensor of user positions (x, y, z)
        bs_pos: (x, y, z) of base station

    Returns:
        (..., 9) geometric features:
            [dx, dy, dz, d_3d, d_xy, sin_phi, cos_phi, sin_theta, cos_theta]
    """
    bs = torch.tensor(bs_pos, dtype=pos.dtype, device=pos.device)
    dx = pos[..., 0] - bs[0]  # Δx
    dy = pos[..., 1] - bs[1]  # Δy
    dz = pos[..., 2] - bs[2]  # Δz

    d_xy = torch.sqrt(dx**2 + dy**2 + 1e-12)  # horizontal distance
    d_3d = torch.sqrt(dx**2 + dy**2 + dz**2 + 1e-12)  # 3D distance

    # Azimuth angle φ (in xy-plane)
    sin_phi = dy / d_xy
    cos_phi = dx / d_xy

    # Elevation angle θ (from xy-plane)
    sin_theta = dz / d_3d
    cos_theta = d_xy / d_3d

    feats = torch.stack(
        [dx, dy, dz, d_3d, d_xy, sin_phi, cos_phi, sin_theta, cos_theta], dim=-1
    )
    return feats


def fourier_features(
    x: torch.Tensor, L: int = FOURIER_LEVELS
) -> torch.Tensor:
    """
    Fourier feature encoding: [sin(2^k π x), cos(2^k π x)] for k=0..L-1.

    Args:
        x: (..., D) input coordinates
        L: number of frequency levels

    Returns:
        (..., D * 2 * L) Fourier features
    """
    # Build frequency multipliers: 2^k * π for k=0..L-1
    k = torch.arange(L, dtype=x.dtype, device=x.device)  # (L,)
    freqs = (2.0 ** k) * torch.pi  # (L,)

    # x: (..., D), freqs: (L,) → xfreq: (..., D, L)
    x_expanded = x.unsqueeze(-1)  # (..., D, 1)
    freqs = freqs.reshape(*([1] * (x.ndim - 1)), 1, L)  # (1, ..., 1, L)
    angles = x_expanded * freqs  # (..., D, L)

    sin_feats = torch.sin(angles)  # (..., D, L)
    cos_feats = torch.cos(angles)  # (..., D, L)

    # Interleave sin/cos per dimension: [sin_d0_k0, cos_d0_k0, ..., sin_dD_kL, cos_dD_kL]
    # Reshape to (..., D * L * 2)
    stacked = torch.stack([sin_feats, cos_feats], dim=-1)  # (..., D, L, 2)
    # Flatten the last 3 dims
    flat = stacked.reshape(*x.shape[:-1], -1)  # (..., D * L * 2)

    return flat


def compute_all_features(
    pos: torch.Tensor,
    bs_pos: Tuple[float, float, float] = BS_POS,
    L: int = FOURIER_LEVELS,
) -> torch.Tensor:
    """
    Compute full input feature vector: geometric + Fourier features.

    Args:
        pos: (..., 3) user positions
        bs_pos: BS coordinates
        L: Fourier levels

    Returns:
        (..., INPUT_DIM) feature vector
    """
    geo = compute_geometric_features(pos, bs_pos)  # (..., 9)
    fourier = fourier_features(pos, L)  # (..., 3*2*L)
    return torch.cat([geo, fourier], dim=-1)


def get_feature_stats() -> dict:
    """Return feature dimension info for config verification."""
    return {
        "geo_dim": GEO_FEAT_DIM,
        "fourier_dim": 3 * 2 * FOURIER_LEVELS,
        "total_input_dim": INPUT_DIM,
        "fourier_levels": FOURIER_LEVELS,
    }
