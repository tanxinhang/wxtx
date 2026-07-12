"""
MLP model: predicts latent channel vector z and log-power from position features.

Architecture:
    6-layer MLP, hidden_dim=512, SiLU activation
    Skip connection at layer 3
    Output: 2*K (complex z) + 1 (log_power)
"""
import torch
import torch.nn as nn
from typing import Optional
from config import INPUT_DIM, HIDDEN_DIM, N_LAYERS, K_LATENT, OUTPUT_DIM, DROPOUT, SKIP_LAYER


class ChannelPredictor(nn.Module):
    """
    MLP that maps input features → channel latent vector + log-power.

    Input:  (B, INPUT_DIM) feature vector
    Output: (B, OUTPUT_DIM) where OUTPUT_DIM = K_LATENT + 1
            - first K_LATENT: real PCA components (K_LATENT//2 complex z dims)
            - last 1: log-power ρ
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        n_layers: int = N_LAYERS,
        output_dim: int = OUTPUT_DIM,
        dropout: float = DROPOUT,
        skip_layer: int = SKIP_LAYER,
        activation: str = "silu",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.output_dim = output_dim
        self.skip_layer = skip_layer
        self.k_latent = (output_dim - 1) // 2

        # Activation
        if activation == "silu":
            self.act_fn = nn.SiLU()
        elif activation == "relu":
            self.act_fn = nn.ReLU()
        elif activation == "gelu":
            self.act_fn = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Hidden layers
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))

        # Skip connection projection (if dimensions differ)
        # layer 0 = first hidden, skip_layer = layer index for skip
        self.skip_proj: Optional[nn.Linear] = None
        if skip_layer > 0 and skip_layer < n_layers - 1:
            # The skip connects input to mid-point, but both have hidden_dim
            # after input_proj. So no projection needed for the skip itself.
            pass

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Kaiming uniform init for Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, input_dim) feature vector

        Returns:
            (B, output_dim) concatenated [z_real, z_imag, log_power]
        """
        h = self.act_fn(self.input_proj(x))
        skip = h  # store for skip connection

        for i, layer in enumerate(self.layers):
            h = self.act_fn(layer(h))
            h = self.dropout(h)
            # Skip connection: add the stored feature at the designated layer
            if i == self.skip_layer and i < self.n_layers - 1:
                h = h + skip

        out = self.output_proj(h)
        return out

    def predict(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict complex latent z and log-power.

        Args:
            x: (B, input_dim) feature vector

        Returns:
            z: (B, K_LATENT) complex latent vector
            log_power: (B,) log-power scalar
        """
        out = self.forward(x)  # (B, 2*K + 1)
        k = self.k_latent
        z_real = out[:, :k]
        z_imag = out[:, k : 2 * k]
        z = torch.complex(z_real, z_imag)
        log_power = out[:, -1]
        return z, log_power
