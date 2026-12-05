"""
PyTorch Neural Distinguisher Architectures for Reduced-Round DES.

Includes:
1. FCNNDistinguisher: 2-hidden-layer MLP (128 -> 256 -> 128 -> 2).
2. CNN1DNaiveDistinguisher: Single-channel 1D-CNN with MaxPool (original baseline).
3. ResNet1D2ChDistinguisher: 2-channel Gohr-style 1D-ResNet over stacked (m, c)
   without pooling, preserving exact bit-index alignment.
4. TransformerDistinguisher: Parameterized token-level Transformer supporting
   byte-level (8-bit, T=16) and nibble-level (4-bit, T=32) tokenization.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FCNNDistinguisher(nn.Module):
    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1DNaiveDistinguisher(nn.Module):
    """
    Single-channel 1D-CNN operating on concatenated [bits(m) || bits(c)]
    with stride-2 MaxPool and Global Average Pooling (standard pure CNN head).
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 128) -> (B, 1, 128)
        h = self.features(x.unsqueeze(1))
        return self.classifier(h)


class CNN1DFlattenDistinguisher(nn.Module):
    """Single-channel 1D-CNN ablation replacing GlobalAvgPool with Flatten(1856)->FC(128)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 29, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x.unsqueeze(1))
        return self.classifier(h)


class ResNet1DGAPDistinguisher(nn.Module):
    """2-channel Gohr-style 1D-ResNet ablation using GlobalAvgPool instead of Flatten(1024)."""

    def __init__(self, channels: int = 16, num_blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[_ResidualBlock1D(channels, kernel_size=3) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2ch = x.view(x.size(0), 2, 64)
        h = self.stem(x_2ch)
        h = self.blocks(h)
        return self.head(h)


class _ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResNet1D2ChDistinguisher(nn.Module):
    """
    2-channel Gohr-style 1D-ResNet over stacked (bits(m), bits(c)) of shape (B, 2, 64).
    A kernel_size=1 stem mixes aligned plaintext/ciphertext bits at each position
    without destructive spatial pooling.
    """

    def __init__(self, channels: int = 32, num_blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[_ResidualBlock1D(channels, kernel_size=3) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 128) -> reshape to (B, 2, 64)
        x_2ch = x.view(x.size(0), 2, 64)
        h = self.stem(x_2ch)
        h = self.blocks(h)
        return self.head(h)


class TransformerDistinguisher(nn.Module):
    """
    Tokenized Transformer distinguisher.
    - token_bits=8 -> T=16 byte-level tokens
    - token_bits=4 -> T=32 nibble-level tokens
    """

    def __init__(
        self,
        token_bits: int = 8,
        d_model: int = 32,
        nhead: int = 4,
        d_ff: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert 128 % token_bits == 0
        self.token_bits = token_bits
        self.num_tokens = 128 // token_bits

        self.embed = nn.Linear(token_bits, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.view(x.size(0), self.num_tokens, self.token_bits)
        h = self.embed(tokens) + self.pos_emb
        for layer in self.layers:
            h = layer(h)
        pooled = h.mean(dim=1)
        return self.head(pooled)

    @torch.no_grad()
    def get_first_layer_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Return head-averaged self-attention matrix (B, T, T) from layer 0."""
        tokens = x.view(x.size(0), self.num_tokens, self.token_bits)
        h = self.embed(tokens) + self.pos_emb
        layer0 = self.layers[0]
        _, attn_weights = layer0.self_attn(
            h, h, h, need_weights=True, average_attn_weights=True
        )
        return attn_weights


def build_model(name: str) -> nn.Module:
    if name == "FCNN":
        return FCNNDistinguisher()
    if name == "CNN1D":
        return CNN1DNaiveDistinguisher()
    if name == "CNN1D-Flatten":
        return CNN1DFlattenDistinguisher()
    if name == "ResNet1D":
        return ResNet1D2ChDistinguisher(channels=16, num_blocks=2)
    if name == "ResNet1D-GAP":
        return ResNet1DGAPDistinguisher(channels=16, num_blocks=2)
    if name == "Transformer-Byte":
        return TransformerDistinguisher(token_bits=8, d_model=32, nhead=4, d_ff=64, num_layers=1)
    if name == "Transformer-Nibble":
        return TransformerDistinguisher(token_bits=4, d_model=32, nhead=4, d_ff=64, num_layers=1)
    raise ValueError(f"Unknown model name: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
