"""Waveform-only CNN: [B, 12, T] -> [B, K] raw logits.

Inspired by Nejedly et al., doi:10.22489/CinC.2021.014; not a reproduction.
Preprocessing and lead masks belong upstream. See doc/person_c.md.
"""
from collections.abc import Sequence

import torch
from torch import nn


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


class ResidualBlock(nn.Module):
    """Two convolutions and a pooled projection shortcut; halves time length."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=2,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels), nn.LeakyReLU(0.01),
            nn.Conv1d(out_channels, out_channels, kernel_size,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.AvgPool1d(2, stride=2, ceil_mode=True, count_include_pad=False),
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
        )
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.shortcut(x))


class ResidualCNN(nn.Module):
    """One downsampling block per channels entry, followed by max pooling.

    Input: floating-point [B,12,T], canonical I,II,III,aVR,aVL,aVF,V1-V6.
    Output: [B,num_classes] logits, without sigmoid or auxiliary inputs.
    T >= min_input_length preserves two final time positions for BatchNorm
    even with a training batch of one. Missing leads stay zero-filled.
    Labels, splits, normalization and padding are the shared pipeline's job.
    """

    def __init__(self, num_classes: int, stem_channels: int = 32,
                 channels: Sequence[int] = (64, 128, 256, 256),
                 stem_kernel_size: int = 15, kernel_size: int = 9,
                 dropout: float = 0.2):
        super().__init__()
        _positive_int("num_classes", num_classes)
        _positive_int("stem_channels", stem_channels)
        channels = tuple(channels)
        if not channels:
            raise ValueError("channels must contain at least one block")
        for channel in channels:
            _positive_int("channel", channel)
        for name, value in (("stem_kernel_size", stem_kernel_size),
                            ("kernel_size", kernel_size)):
            _positive_int(name, value)
            if value % 2 == 0:
                raise ValueError(f"{name} must be odd")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.num_classes = num_classes
        self.min_input_length = 2 * 2 ** (len(channels) + 1)
        self.stem = nn.Sequential(
            nn.Conv1d(12, stem_channels, stem_kernel_size, stride=2,
                      padding=stem_kernel_size // 2, bias=False),
            nn.BatchNorm1d(stem_channels), nn.LeakyReLU(0.01),
        )
        blocks = []
        previous = stem_channels
        for channel in channels:
            blocks.append(ResidualBlock(previous, channel, kernel_size))
            previous = channel
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(previous, num_classes)

    def forward_features(self, waveforms: torch.Tensor,
                         time_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return pooled [B,D] features before classifier dropout.

        Optional bool [B,T] valid-prefix mask from A; omitted means all valid.

        Padded input values are zeroed. At pooling, keep only feature positions
        whose stride-aligned input anchor is valid (ceil(valid_length / stride)).
        This excludes padded positions from max selection, but does not remove
        padding effects from BatchNorm statistics or boundary receptive fields.
        """
        if waveforms.ndim != 3 or waveforms.shape[1] != 12:
            raise ValueError("Expected waveforms with shape [B, 12, T]")
        if waveforms.shape[0] == 0 or waveforms.shape[2] < self.min_input_length:
            raise ValueError(f"Require B >= 1 and T >= {self.min_input_length}")
        if not waveforms.is_floating_point():
            raise TypeError("Waveforms must be floating point")
        if time_mask is not None:
            if time_mask.dtype != torch.bool or time_mask.shape != (waveforms.shape[0], waveforms.shape[2]):
                raise ValueError("time_mask must be bool [B,T]")
            if time_mask.device != waveforms.device:
                raise ValueError("time_mask and waveforms must be on the same device")
            if not time_mask[:, 0].all() or (time_mask[:, 1:] & ~time_mask[:, :-1]).any():
                raise ValueError("time_mask must have a nonempty valid prefix followed by right padding")
            waveforms = waveforms.masked_fill(~time_mask[:, None, :], 0)
        features = self.blocks(self.stem(waveforms))
        if time_mask is not None:
            stride = 2 ** (len(self.blocks) + 1)
            feature_mask = time_mask[:, ::stride]
            features = features.masked_fill(~feature_mask[:, None, :], float('-inf'))
        return self.pool(features).squeeze(-1)

    def forward(self, waveforms: torch.Tensor,
                time_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return raw logits; the historical classifier/dropout path is unchanged."""
        return self.classifier(self.dropout(self.forward_features(waveforms, time_mask)))


def count_trainable_parameters(model: nn.Module) -> int:
    """Count scalar parameters eligible for optimization."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
