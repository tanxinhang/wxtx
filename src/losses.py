"""
Loss functions for channel prediction.

NMSE:  Normalized Mean Squared Error on complex channel
       L_NMSE = sum(|Ĥ-H|²) / sum(|H|²)

PAS:   Power Angular Spectrum cosine similarity
       FFT2 over BS antenna dims → |·|² → average over UE+subcarrier → CosSim

PDP:   Power Delay Profile cosine similarity
       IFFT over subcarrier dim → |·|² → average over BS+UE → CosSim
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from channel_preproc import reshape_to_array
from config import EPS


def nmse_loss(
    H_pred: torch.Tensor, H_true: torch.Tensor, reduce_dims: Optional[Tuple[int, ...]] = None
) -> torch.Tensor:
    """
    Normalized MSE: |Ĥ - H|² / |H|².

    Args:
        H_pred: (B, ...) complex predicted channel
        H_true: (B, ...) complex true channel
        reduce_dims: dims to reduce over. If None, reduces over all dims except batch.

    Returns:
        Scalar NMSE (mean over batch)
    """
    if reduce_dims is None:
        reduce_dims = tuple(range(1, H_pred.ndim))

    diff = H_pred - H_true
    num = torch.sum(torch.abs(diff) ** 2, dim=reduce_dims)
    den = torch.sum(torch.abs(H_true) ** 2, dim=reduce_dims).clamp_min(EPS)

    return (num / den).mean()


def compute_pas(
    H: torch.Tensor, avg_dims: Optional[Tuple[int, ...]] = None
) -> torch.Tensor:
    """
    Compute Power Angular Spectrum (PAS) at the BS.

    Steps:
        1. Reshape H to (B, 16, 8, 2, 1, 2, 2, 192)
        2. 2D FFT over dims (-7, -6) = (M_H, M_V) → BS angle domain
        3. Power: |·|²
        4. Average over specified dims (non-angle dims)
        5. Flatten angle dims → (B, 256)

    Args:
        H: (B, 256, 4, 192) complex
        avg_dims: dims to average over in the reshaped tensor (0-indexed).
                  Default: (3,4,5,6,7) = (M_P, N_H, N_V, N_P, S)

    Returns:
        pas: (B, 256) power angular spectrum
    """
    H_r = reshape_to_array(H)  # (B, 16, 8, 2, 1, 2, 2, 192)

    # 2D FFT over BS antenna horizontal/vertical dims
    H_ang = torch.fft.fft2(H_r, dim=(-7, -6), norm="ortho")

    # Power in angle domain
    pas_full = torch.abs(H_ang) ** 2  # (B, 16, 8, 2, 1, 2, 2, 192)

    if avg_dims is None:
        # Average over M_P(=3), N_H(=4), N_V(=5), N_P(=6), S(=7)
        # In 0-indexed after batch: dims 3,4,5,6,7 (0-indexed from the 7 spatial dims)
        avg_dims = (-5, -4, -3, -2, -1)  # relative to last dims

    # Average
    pas = pas_full.mean(dim=avg_dims)  # (B, 16, 8)

    # Flatten to (B, 256)
    pas = pas.reshape(pas.shape[0], -1)
    return pas


def compute_pdp(
    H: torch.Tensor, avg_dims: Optional[Tuple[int, ...]] = None
) -> torch.Tensor:
    """
    Compute Power Delay Profile (PDP).

    Steps:
        1. Reshape H to (B, 16, 8, 2, 1, 2, 2, 192)
        2. IFFT over dim (-1) = S → delay domain
        3. Power: |·|²
        4. Average over specified dims (non-delay dims)

    Args:
        H: (B, 256, 4, 192) complex
        avg_dims: dims to average over. Default: (-7,-6,-5,-4,-3,-2) = all spatial dims except S

    Returns:
        pdp: (B, 192) power delay profile
    """
    H_r = reshape_to_array(H)  # (B, 16, 8, 2, 1, 2, 2, 192)

    # IFFT over subcarrier dim → delay domain
    H_delay = torch.fft.ifft(H_r, dim=-1, norm="ortho")

    # Power in delay domain
    pdp_full = torch.abs(H_delay) ** 2  # (B, 16, 8, 2, 1, 2, 2, 192)

    if avg_dims is None:
        # Average over BS: M_H(-7), M_V(-6), M_P(-5)
        # and UE: N_H(-4), N_V(-3), N_P(-2)
        avg_dims = (-7, -6, -5, -4, -3, -2)

    pdp = pdp_full.mean(dim=avg_dims)  # (B, 192)
    return pdp


def cos_sim(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Cosine similarity along a dimension.

    Returns:
        Scalar in [-1, 1] per batch element (averaged over dim)
    """
    a_norm = F.normalize(a, p=2, dim=dim)
    b_norm = F.normalize(b, p=2, dim=dim)
    return (a_norm * b_norm).sum(dim=dim)


def pas_loss(
    H_pred: torch.Tensor, H_true: torch.Tensor
) -> torch.Tensor:
    """
    PAS loss: 1 - CosSim(PAS_pred, PAS_true).
    """
    pas_pred = compute_pas(H_pred)
    pas_true = compute_pas(H_true)
    sim = cos_sim(pas_pred, pas_true, dim=-1)  # (B,)
    return (1.0 - sim).mean()


def pdp_loss(
    H_pred: torch.Tensor, H_true: torch.Tensor
) -> torch.Tensor:
    """
    PDP loss: 1 - CosSim(PDP_pred, PDP_true).
    """
    pdp_pred = compute_pdp(H_pred)
    pdp_true = compute_pdp(H_true)
    sim = cos_sim(pdp_pred, pdp_true, dim=-1)  # (B,)
    return (1.0 - sim).mean()


def latent_mse_loss(
    z_pred: torch.Tensor, z_true: torch.Tensor
) -> torch.Tensor:
    """
    Normalized latent space MSE: |ẑ - z|² / (|z|² + ε).

    Args:
        z_pred: (B, K) complex predicted latent
        z_true: (B, K) complex true latent

    Returns:
        Scalar loss
    """
    num = torch.sum(torch.abs(z_pred - z_true) ** 2, dim=-1)
    den = torch.sum(torch.abs(z_true) ** 2, dim=-1).clamp_min(EPS)
    return (num / den).mean()


class CombinedLoss(nn.Module):
    """
    Combined loss: λ_z·L_z + λ_H·L_NMSE + λ_PAS·L_PAS + λ_PDP·L_PDP.

    Supports λ_z annealing via set_lambda_z().
    """

    def __init__(
        self,
        lambda_z: float = 0.1,
        lambda_h: float = 0.2,
        lambda_pas: float = 0.35,
        lambda_pdp: float = 0.35,
    ):
        super().__init__()
        self.lambda_z = lambda_z
        self.lambda_h = lambda_h
        self.lambda_pas = lambda_pas
        self.lambda_pdp = lambda_pdp

    def set_lambda_z(self, value: float):
        self.lambda_z = value

    def forward(
        self,
        H_pred: torch.Tensor,
        H_true: torch.Tensor,
        z_pred: torch.Tensor,
        z_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.

        Returns:
            total_loss: scalar
            loss_dict: dict with individual loss components for logging
        """
        l_z = latent_mse_loss(z_pred, z_true)
        l_nmse = nmse_loss(H_pred, H_true)
        l_pas = pas_loss(H_pred, H_true)
        l_pdp = pdp_loss(H_pred, H_true)

        total = (
            self.lambda_z * l_z
            + self.lambda_h * l_nmse
            + self.lambda_pas * l_pas
            + self.lambda_pdp * l_pdp
        )

        loss_dict = {
            "total": total.item(),
            "l_z": l_z.item(),
            "l_nmse": l_nmse.item(),
            "l_pas": l_pas.item(),
            "l_pdp": l_pdp.item(),
        }
        return total, loss_dict
