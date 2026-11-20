"""Convolution-free waveform Transformer: [B, 12, T] -> [B, K] raw logits.

Informed by Natarajan et al. (2021), "Convolution-free waveform transformers for
multi-lead ECG classification", Computing in Cardiology. Not a reproduction.
Preprocessing and lead masks belong upstream. See doc/person_d.md.
"""
import math

import torch
from torch import nn


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


class WaveformTransformer(nn.Module):
    """Patch tokens + learned positions + Transformer encoder + masked mean pool.

    Input: floating-point [B,12,T], canonical I,II,III,aVR,aVL,aVF,V1-V6, with
    1 <= T <= max_length. Output: [B,num_classes] logits, without sigmoid.

    Each token is one non-overlapping time patch of patch_size samples taken
    from all 12 leads at once (12 * patch_size values), mapped to d_model with
    a single linear layer. No convolution is used anywhere in the model.
    """

    def __init__(self, num_classes: int, patch_size: int = 50, d_model: int = 128,
                 num_layers: int = 4, num_heads: int = 8, ff_dim: int = 256,
                 dropout: float = 0.1, max_length: int = 5000):
        super().__init__()
        _positive_int("num_classes", num_classes)
        _positive_int("patch_size", patch_size)
        _positive_int("d_model", d_model)
        _positive_int("num_layers", num_layers)
        _positive_int("num_heads", num_heads)
        _positive_int("ff_dim", ff_dim)
        _positive_int("max_length", max_length)
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.num_classes = num_classes
        self.patch_size = patch_size
        self.max_length = max_length
        self.max_tokens = math.ceil(max_length / patch_size)

        self.patch_embedding = nn.Linear(12 * patch_size, d_model)

        self.position_embedding = nn.Parameter(torch.zeros(1, self.max_tokens, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)

        # Pre-LayerNorm encoder layers are more stable to train from scratch.
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_feedforward=ff_dim,
                                           dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward_features(self, waveforms: torch.Tensor,
                         time_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return pooled [B,D] features before classifier dropout.

        Optional bool [B,T] valid-prefix mask from A; omitted means all valid.

        Padded input values are zeroed. A token is valid when its first sample
        is valid, so a valid length L keeps ceil(L / patch_size) tokens. Invalid
        tokens are hidden from attention (as keys) and from the final mean pool.
        """
        if waveforms.ndim != 3 or waveforms.shape[1] != 12:
            raise ValueError("Expected waveforms with shape [B, 12, T]")
        batch_size = waveforms.shape[0]
        length = waveforms.shape[2]
        if batch_size == 0 or length == 0 or length > self.max_length:
            raise ValueError(f"Require B >= 1 and 1 <= T <= {self.max_length}")
        if not waveforms.is_floating_point():
            raise TypeError("Waveforms must be floating point")

        if time_mask is not None:
            if time_mask.dtype != torch.bool or time_mask.shape != (batch_size, length):
                raise ValueError("time_mask must be bool [B,T]")
            if time_mask.device != waveforms.device:
                raise ValueError("time_mask and waveforms must be on the same device")
            if not time_mask[:, 0].all() or (time_mask[:, 1:] & ~time_mask[:, :-1]).any():
                raise ValueError("time_mask must have a nonempty valid prefix followed by right padding")
            waveforms = waveforms.masked_fill(~time_mask[:, None, :], 0)

        num_tokens = math.ceil(length / self.patch_size)
        extra = num_tokens * self.patch_size - length
        if extra > 0:
            waveforms = nn.functional.pad(waveforms, (0, extra))

        # [B,12,N*P] -> [B,12,N,P] -> [B,N,12,P] -> [B,N,12*P]
        patches = waveforms.reshape(batch_size, 12, num_tokens, self.patch_size)
        patches = patches.permute(0, 2, 1, 3)
        patches = patches.reshape(batch_size, num_tokens, 12 * self.patch_size)

        tokens = self.patch_embedding(patches)
        tokens = tokens + self.position_embedding[:, :num_tokens]
        tokens = self.embedding_dropout(tokens)

        if time_mask is None:
            token_valid = torch.ones(batch_size, num_tokens, dtype=torch.bool,
                                     device=waveforms.device)
        else:
            token_valid = time_mask[:, ::self.patch_size]

        encoded = self.encoder(tokens, src_key_padding_mask=~token_valid)

        encoded = encoded.masked_fill(~token_valid.unsqueeze(-1), 0)
        valid_counts = token_valid.sum(dim=1, keepdim=True).to(encoded.dtype)
        pooled = encoded.sum(dim=1) / valid_counts
        return pooled

    def forward(self, waveforms: torch.Tensor,
                time_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return raw logits; the historical classifier/dropout path is unchanged."""
        return self.classifier(self.dropout(self.forward_features(waveforms, time_mask)))


def count_trainable_parameters(model: nn.Module) -> int:
    """Count scalar parameters eligible for optimization."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
