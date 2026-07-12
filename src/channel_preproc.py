"""
Channel preprocessing: angle-delay domain transform + PCA compression.

Pipeline:
    H_raw (P, 256, 4, 192)
        → reshape to (P, 16, 8, 2, 1, 2, 2, 192)
        → 2D FFT over BS antenna dims (16, 8)   [angle domain]
        → IFFT over subcarrier dim (192)          [delay domain]
        → G (angle-delay channel)
        → flatten + complex→real2x
        → PCA/KL transform → latent z
        → also compute log-power ρ

Inverse:
    z → PCA inverse → real2x→complex → unflatten
        → FFT over subcarrier dim (192)           [back to freq]
        → 2D IFFT over BS antenna dims (16, 8)   [back to antenna]
        → reshape to (P, 256, 4, 192)
        → apply power scaling
"""
import numpy as np
import torch
from sklearn.decomposition import IncrementalPCA
import pickle
import os
from typing import Tuple, Optional

from config import (
    M_H, M_V, M_P, N_H, N_V, N_P, S, M, N,
    K_LATENT, EPS, DEVICE,
)


def reshape_to_array(H: torch.Tensor) -> torch.Tensor:
    """
    Reshape channel from (..., 256, 4, 192) to (..., 16, 8, 2, 1, 2, 2, 192).

    Dimensions after reshape:
        0: batch
        1: M_H = 16  (BS horizontal)
        2: M_V = 8   (BS vertical)
        3: M_P = 2   (BS polarization)
        4: N_H = 1   (UE horizontal)
        5: N_V = 2   (UE vertical)
        6: N_P = 2   (UE polarization)
        7: S = 192   (subcarriers)
    """
    batch_dims = H.shape[:-3]
    H_flat_batch = H.reshape(-1, M, N, S)
    H_reshaped = H_flat_batch.reshape(-1, M_H, M_V, M_P, N_H, N_V, N_P, S)
    if len(batch_dims) > 0:
        H_reshaped = H_reshaped.reshape(*batch_dims, M_H, M_V, M_P, N_H, N_V, N_P, S)
    return H_reshaped


def reshape_from_array(G: torch.Tensor) -> torch.Tensor:
    """
    Inverse of reshape_to_array.
    (..., 16, 8, 2, 1, 2, 2, 192) → (..., 256, 4, 192)
    """
    batch_dims = G.shape[:-7]
    G_flat_batch = G.reshape(-1, M_H, M_V, M_P, N_H, N_V, N_P, S)
    G_reshaped = G_flat_batch.reshape(-1, M, N, S)
    if len(batch_dims) > 0:
        G_reshaped = G_reshaped.reshape(*batch_dims, M, N, S)
    return G_reshaped


def angle_delay_transform(H: torch.Tensor) -> torch.Tensor:
    """
    Transform channel to angle-delay domain.

    Steps:
        1. Reshape to (..., 16, 8, 2, 1, 2, 2, 192)
        2. 2D FFT over BS antenna dims (16, 8) — to BS angle domain
        3. IFFT over subcarrier dim (192) — to delay domain

    Uses orthogonal normalized FFT/IFFT so the transform is unitary.
    """
    H_reshaped = reshape_to_array(H)  # (..., 16, 8, 2, 1, 2, 2, 192)

    # 2D FFT over dims (-7, -6) = (M_H, M_V) — normalized, orthogonal
    H_ang = torch.fft.fft2(H_reshaped, dim=(-7, -6), norm="ortho")

    # IFFT over dim (-1) = S — normalized, orthogonal
    G = torch.fft.ifft(H_ang, dim=-1, norm="ortho")

    return G  # angle-delay domain


def inverse_angle_delay_transform(G: torch.Tensor) -> torch.Tensor:
    """
    Transform from angle-delay domain back to antenna-frequency domain.

    Steps:
        1. FFT over subcarrier dim (192) — back to frequency domain
        2. 2D IFFT over BS antenna dims (16, 8) — back to antenna domain
        3. Reshape back to (..., 256, 4, 192)
    """
    # FFT over dim (-1) = S
    H_ang = torch.fft.fft(G, dim=-1, norm="ortho")

    # 2D IFFT over dims (-7, -6) = (M_H, M_V)
    H_reshaped = torch.fft.ifft2(H_ang, dim=(-7, -6), norm="ortho")

    return reshape_from_array(H_reshaped)


def complex_to_real_matrix(H_complex: np.ndarray) -> np.ndarray:
    """
    Convert complex-valued channel array to real-valued for PCA.

    H_complex: (P, D1, D2, ..., Dn) complex
    Returns:   (P, 2 * D1 * D2 * ... * Dn) real
    """
    P = H_complex.shape[0]
    H_flat = H_complex.reshape(P, -1)  # (P, D)
    # Stack real and imaginary parts
    H_real = np.concatenate([H_flat.real, H_flat.imag], axis=-1)  # (P, 2*D)
    return H_real


def real_matrix_to_complex(H_real: np.ndarray, complex_shape: tuple) -> np.ndarray:
    """
    Convert real-valued PCA output back to complex channel.

    H_real:       (P, 2*D) real
    complex_shape: (D1, D2, ..., Dn) — target complex shape per sample
    Returns:       (P, D1, D2, ..., Dn) complex
    """
    P = H_real.shape[0]
    D = H_real.shape[1] // 2
    H_real_part = H_real[:, :D]
    H_imag_part = H_real[:, D:]
    H_complex = H_real_part + 1j * H_imag_part
    return H_complex.reshape(P, *complex_shape)


class ChannelPCA:
    """
    PCA-based channel compressor operating in angle-delay domain.

    Usage:
        pca = ChannelPCA(K=128)
        pca.fit(train_H)                          # H: (P, 256, 4, 192) complex np
        z, log_power = pca.encode(train_H)         # z: (P, K) complex, log_power: (P,)
        H_recon = pca.decode(z, log_power)          # H_recon: (P, 256, 4, 192) complex
    """

    def __init__(self, K: int = K_LATENT):
        self.K = K
        self.ipca: Optional[IncrementalPCA] = None
        self.complex_shape: Optional[tuple] = None  # shape after angle-delay transform, per sample
        self.mean_power: Optional[float] = None
        self._torch_components: Optional[torch.Tensor] = None  # cached PCA components
        self._torch_mean: Optional[torch.Tensor] = None        # cached PCA mean

    def _preprocess(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert numpy H to angle-delay domain and prepare for PCA.

        Args:
            H: (P, 256, 4, 192) complex64 numpy array

        Returns:
            H_real: (P, 2*D) real matrix for PCA
            log_power: (P,) log of per-sample normalized power
        """
        P = H.shape[0]
        H_torch = torch.from_numpy(H.astype(np.complex64))
        G = angle_delay_transform(H_torch)  # (P, 16, 8, 2, 1, 2, 2, 192) complex

        self.complex_shape = G.shape[1:]  # (16, 8, 2, 1, 2, 2, 192)

        # Compute per-sample power
        # |G|²_F summed over all dims = |H|²_F (unitary transform)
        power = torch.sum(G.abs() ** 2, dim=tuple(range(1, G.ndim)))  # (P,)
        # Normalized power: divide by (M*N*S)
        norm_power = power / (M * N * S)
        self.mean_power = float(norm_power.mean())

        log_power = torch.log(norm_power + EPS).numpy()  # (P,)

        # Separate power: G_unit = G * exp(-log_power/2)
        # For PCA, we work with the unit-power shape
        scale = torch.exp(-0.5 * torch.tensor(log_power, dtype=torch.float32))
        G_unit = (G * scale.reshape(-1, *([1] * (G.ndim - 1)))).cpu().numpy()

        # Convert to real
        H_real = complex_to_real_matrix(G_unit)  # (P, 2*D)
        return H_real, log_power

    def fit(self, H: np.ndarray, batch_size: int = 200):
        """
        Fit IncrementalPCA on angle-delay domain channels.

        Args:
            H: (P, 256, 4, 192) complex64 training channels
            batch_size: batch size for IncrementalPCA partial_fit
        """
        P = H.shape[0]
        H_real, self._fitted_log_power = self._preprocess(H)

        D = H_real.shape[1]  # total real dims
        print(f"[PCA] Fitting IncrementalPCA: {P} samples, {D} real features → K={self.K}")
        print(f"[PCA] Mean normalized power (log): {self.mean_power:.4f}")

        # batch_size must be >= n_components for first partial_fit
        effective_batch = max(batch_size, self.K)
        self.ipca = IncrementalPCA(n_components=self.K, batch_size=effective_batch)

        # partial_fit in batches for memory efficiency
        n_batches = int(np.ceil(P / batch_size))
        for i in range(n_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, P)
            self.ipca.partial_fit(H_real[start:end])
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  PCA batch {i+1}/{n_batches}, "
                      f"cumulative variance: {self.ipca.explained_variance_ratio_.sum():.4f}")

        total_var = self.ipca.explained_variance_ratio_.sum()
        print(f"[PCA] Fitted. Total explained variance ratio (K={self.K}): {total_var:.4f}")

    def encode(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode channels to latent vectors.

        Args:
            H: (P, 256, 4, 192) complex64

        Returns:
            z: (P, K//2) complex latent vectors (K PCA real dims → K//2 complex dims)
            log_power: (P,) log-power scalars
        """
        H_real, log_power = self._preprocess(H)
        z_real = self.ipca.transform(H_real)  # (P, K)
        # Convert back to complex: first half = real, second half = imag
        K_half = self.K // 2
        z = z_real[:, :K_half] + 1j * z_real[:, K_half:]
        return z.astype(np.complex64), log_power.astype(np.float32)

    def decode(self, z: np.ndarray, log_power: np.ndarray) -> np.ndarray:
        """
        Decode latent vectors back to channels.

        Args:
            z: (P, K//2) complex latent (K//2 complex = K real PCA dims)
            log_power: (P,) log-power

        Returns:
            H: (P, 256, 4, 192) complex64
        """
        P = z.shape[0]
        # Convert complex z to real
        z_real = np.concatenate([z.real, z.imag], axis=-1)  # (P, 2*K_half)

        # PCA inverse
        G_unit_real = self.ipca.inverse_transform(z_real)  # (P, 2*D)

        # Convert to complex
        G_unit = real_matrix_to_complex(G_unit_real, self.complex_shape)  # complex shape

        # Apply power scaling
        G_torch = torch.from_numpy(G_unit.astype(np.complex64))
        scale = torch.exp(0.5 * torch.tensor(log_power, dtype=torch.float32))
        G = G_torch * scale.reshape(-1, *([1] * (G_torch.ndim - 1)))

        # Inverse angle-delay transform
        H = inverse_angle_delay_transform(G)
        return H.numpy().astype(np.complex64)

    def reconstruct(self, H: np.ndarray) -> np.ndarray:
        """
        Full encode-decode roundtrip for reconstruction quality audit.

        Args:
            H: (P, 256, 4, 192) complex64

        Returns:
            H_recon: same shape, PCA-reconstructed
        """
        z, log_power = self.encode(H)
        return self.decode(z, log_power)

    def get_torch_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get PCA components and mean as torch tensors for differentiable decoding.
        Results are cached after first call.

        Returns:
            components: (K, 2*D) float32 — PCA components (V^T from SVD)
            mean: (2*D,) float32 — PCA mean vector
        """
        if self._torch_components is None:
            self._torch_components = torch.from_numpy(
                self.ipca.components_.astype(np.float32)
            )
            self._torch_mean = torch.from_numpy(
                self.ipca.mean_.astype(np.float32)
            )
        return self._torch_components, self._torch_mean

    def decode_torch(
        self, z: torch.Tensor, log_power: torch.Tensor
    ) -> torch.Tensor:
        """
        Differentiable decode: latent z + log_power → channel H.

        All operations are in PyTorch, so gradients flow through to z and log_power.

        Args:
            z: (B, K//2) complex torch tensor
            log_power: (B,) float torch tensor

        Returns:
            H: (B, 256, 4, 192) complex torch tensor
        """
        components, mean = self.get_torch_params()
        device = z.device
        components = components.to(device)
        mean = mean.to(device)
        B = z.shape[0]
        D = components.shape[1] // 2  # complex feature dim

        # Complex z → real: (B, K//2) → (B, K)
        z_real = torch.cat([z.real, z.imag], dim=-1)  # (B, K)

        # PCA inverse: G_unit_real = z_real @ components + mean
        G_unit_real = z_real @ components + mean.unsqueeze(0)  # (B, 2*D)

        # Real → complex: split at D
        G_unit_real_part = G_unit_real[:, :D]
        G_unit_imag_part = G_unit_real[:, D:]
        G_unit_complex = torch.complex(G_unit_real_part, G_unit_imag_part)  # (B, D)

        # Reshape back to angle-delay domain shape
        G_unit = G_unit_complex.reshape(B, *self.complex_shape)

        # Apply power scaling: G = G_unit * exp(log_power / 2)
        scale = torch.exp(0.5 * log_power)
        scale_shape = (-1,) + (1,) * (G_unit.ndim - 1)
        G = G_unit * scale.reshape(scale_shape)

        # Inverse angle-delay transform (fully differentiable torch.fft)
        H = inverse_angle_delay_transform(G)

        return H
        z, log_power = self.encode(H)
        return self.decode(z, log_power)

    def save(self, path: str):
        """Save PCA model to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "ipca": self.ipca,
            "complex_shape": self.complex_shape,
            "mean_power": self.mean_power,
            "K": self.K,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[PCA] Saved to {path}")

    def load(self, path: str):
        """Load PCA model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.ipca = data["ipca"]
        self.complex_shape = data["complex_shape"]
        self.mean_power = data["mean_power"]
        self.K = data["K"]
        print(f"[PCA] Loaded from {path} (K={self.K})")
