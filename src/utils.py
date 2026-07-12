"""
Utility functions for WXTX baseline.
"""
import os
import json
import torch
import numpy as np


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_setup(setup_path: str) -> dict:
    """Load Round1_Setup.json."""
    with open(setup_path, "r") as f:
        return json.load(f)


def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def complex_to_real2d(c: torch.Tensor) -> torch.Tensor:
    """
    Convert complex tensor to real with real/imag stacked as last dimension.
    Input:  (..., ) complex
    Output: (..., 2) real, where [...,0] = real, [...,1] = imag
    """
    return torch.stack([c.real, c.imag], dim=-1)


def real2d_to_complex(r: torch.Tensor) -> torch.Tensor:
    """
    Convert real tensor with last dim=2 back to complex.
    Input:  (..., 2)
    Output: (..., ) complex
    """
    return torch.complex(r[..., 0], r[..., 1])


def db(x: torch.Tensor) -> torch.Tensor:
    """Convert linear magnitude/power ratio to decibels. x assumed to be positive ratio."""
    return 10.0 * torch.log10(x + 1e-12)


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Detach, move to CPU, and convert to numpy."""
    return t.detach().cpu().numpy()


def get_model_size(model: torch.nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
