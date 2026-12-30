"""Trainable teacher-only tokens for structured hidden information."""

from __future__ import annotations

import torch
from torch import nn


class PrivateTokenEncoder(nn.Module):
    """Map structured private records to extra Transformer input tokens."""

    def __init__(self, d_model: int, d_id: int, max_tokens: int,
                 n_kinds: int = 8, n_groups: int = 128) -> None:
        super().__init__()
        self.identity = nn.Linear(d_id, d_model)
        self.kind = nn.Embedding(n_kinds, d_model, padding_idx=0)
        self.group = nn.Embedding(n_groups, d_model)
        self.ordinal = nn.Embedding(max_tokens, d_model)
        self.depth = nn.Embedding(max_tokens, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, records: torch.Tensor, mask: torch.Tensor,
                identity_table: torch.Tensor) -> torch.Tensor:
        # (identity_row, kind, group, ordinal, depth)
        row = records[..., 0].long().clamp(0, identity_table.shape[0] - 1)
        kind = records[..., 1].long()
        group = records[..., 2].long().clamp(0, self.group.num_embeddings - 1)
        ordinal = records[..., 3].long().clamp(0, self.ordinal.num_embeddings - 1)
        depth = records[..., 4].long().clamp(0, self.depth.num_embeddings - 1)
        # Reading the public identity table must not let private loss update
        # the frozen public tokenizer.
        x = self.identity(identity_table.detach()[row])
        x = x + self.kind(kind) + self.group(group) + self.ordinal(ordinal) + self.depth(depth)
        return self.norm(x) * mask.unsqueeze(-1).to(x.dtype)
