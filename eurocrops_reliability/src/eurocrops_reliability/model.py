"""Small temporal Transformer matching the official EuroCropsML baseline."""

from __future__ import annotations

import math

import torch
from torch import nn


class DayOfYearEncoding(nn.Module):
    """Sinusoidal day-of-year encoding indexed by acquisition date."""

    def __init__(self, d_model: int, max_days: int = 366, period: float = 1000.0) -> None:
        super().__init__()
        positions = torch.arange(max_days, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(period) / d_model)
        )
        table = torch.zeros(max_days, d_model, dtype=torch.float32)
        table[:, 0::2] = torch.sin(positions * frequencies)
        table[:, 1::2] = torch.cos(positions * frequencies[: table[:, 1::2].shape[1]])
        self.register_buffer("table", table, persistent=False)

    def forward(self, dates: torch.Tensor) -> torch.Tensor:
        if dates.min() < 0 or dates.max() >= len(self.table):
            raise ValueError("Day-of-year indices must lie in [0, 365]")
        return self.table[dates]


class SmallTemporalTransformer(nn.Module):
    """One-layer Transformer with masked mean pooling."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        dim_feedforward: int = 264,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_norm = nn.LayerNorm(in_channels)
        self.input_projection = nn.Linear(in_channels, d_model)
        self.date_encoding = DayOfYearEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def reset_classifier(self, num_classes: int) -> None:
        """Replace the source-domain head before target fine-tuning."""
        self.num_classes = num_classes
        replacement = nn.Linear(self.classifier.in_features, num_classes)
        replacement.to(device=self.classifier.weight.device, dtype=self.classifier.weight.dtype)
        self.classifier = replacement

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.input_projection(self.input_norm(data))
        encoded = encoded + self.date_encoding(dates)
        encoded = self.encoder(encoded, src_key_padding_mask=padding_mask)

        valid = (~padding_mask).unsqueeze(-1).to(encoded.dtype)
        denominator = valid.sum(dim=1).clamp_min(1.0)
        embedding = (encoded * valid).sum(dim=1) / denominator
        return self.classifier(embedding), embedding

