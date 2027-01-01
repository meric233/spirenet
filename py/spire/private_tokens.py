"""Trainable teacher-only tokens for structured hidden information."""

from __future__ import annotations

import torch
from torch import nn
from dataclasses import replace
import numpy as np


class RecordKind:
    PAD = 0
    DRAW = 1
    ENCOUNTER = 2
    RELIC = 3


class EncounterGroup:
    NORMAL = 1
    ELITE = 2
    BOSS = 3
    EVENT = 4
    ANCIENT = 5


def relic_group(bag: int, rarity: int, back: bool) -> int:
    """Stable group code for one v0.115 player/shared relic deque."""
    assert bag in (0, 1) and 0 <= rarity < 8
    return 1 + ((bag * 8 + rarity) * 2 + int(back))


def encounter_group(act_offset: int, category: int) -> int:
    """Stable group for one prepared list in one act."""
    assert 0 <= act_offset < 16 and 1 <= category <= 7
    return 16 + act_offset * 8 + category


def pack_records(records, max_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad records into the fixed teacher input shape (P, 5)."""
    if max_tokens <= 0 or len(records) > max_tokens:
        raise ValueError("private record count exceeds configured capacity")
    packed = torch.zeros((max_tokens, 5), dtype=torch.long)
    mask = torch.zeros(max_tokens, dtype=torch.bool)
    for i, record in enumerate(records):
        identity, kind, group, ordinal, depth = record
        if kind not in (RecordKind.DRAW, RecordKind.ENCOUNTER, RecordKind.RELIC):
            raise ValueError(f"invalid private record kind {kind}")
        if min(identity, group, ordinal, depth) < 0:
            raise ValueError("private record fields must be non-negative")
        packed[i] = torch.tensor((identity, kind, group, ordinal, depth), dtype=torch.long)
        mask[i] = True
    return packed, mask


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
        # Inert at birth, like SpireNet's zero-gated mechanism adapters. A warm-started public
        # policy therefore produces exactly its original logits until this gate learns to open.
        self.output_scale = nn.Parameter(torch.zeros(()))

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
        return self.norm(x) * self.output_scale.to(x.dtype) * mask.unsqueeze(-1).to(x.dtype)


class StaticPackSource:
    """Attach one prebuilt teacher pack to every job from an episode source."""

    def __init__(self, inner, records: np.ndarray, mask: np.ndarray) -> None:
        self.inner = inner
        self.records = np.asarray(records, dtype=np.int64)
        self.mask = np.asarray(mask, dtype=np.bool_)
        if self.records.ndim != 2 or self.records.shape[1] != 5 or self.mask.shape != (self.records.shape[0],):
            raise ValueError("invalid teacher pack shapes")

    def next_job(self, env_id: int):
        job = self.inner.next_job(env_id)
        if job is None:
            return None
        return replace(job, private_records=self.records.copy(), private_mask=self.mask.copy())

    @property
    def exhausted(self):
        return self.inner.exhausted
