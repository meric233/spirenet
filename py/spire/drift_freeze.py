"""DRIFT-STS2 initialization: frozen pretrained tokenizer, fresh Transformer."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .vocab import Catalog, Vocab


TOKEN_ENCODER_ROOTS = frozenset({
    "ids", "static", "type_emb", "in_proj", "link_own", "link_rel",
    "phi_var", "phi_kid", "in_norm", "multiseat_intent_missing",
    "coop_screen", "forecast_in", "forecast_gate", "calc_in", "calc_gate",
    "ahead_in", "ahead_gate", "mend_target_gate", "history_proj",
    "structured_obs", "public_inputs_v2", "relic_mech", "class_mech",
    "tactical_mech", "fool_mech", "crystal_mech", "class_deck_mech",
})

TRAINABLE_ROOTS = frozenset({
    "cond_asc", "cond_seats", "cond_char", "cond_mlp", "blocks",
    "out_norm", "act_refs", "act_ctx", "act_score", "value_head",
    "val_dist", "aux_head", "critic", "plan_cond_emb", "plan_global_emb",
    "plan_post_emb", "ban_cond_proj",
    "private_tokens",
    "critic_private_tokens",
})


def _digest(tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    t = tensor.detach().cpu().contiguous()
    h.update(str(t.dtype).encode("ascii"))
    h.update(b"\0")
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def install_frozen_tokenizer(
    net: nn.Module,
    checkpoint_path: str | Path,
    *,
    vocab: Vocab,
    catalog: Catalog | None,
) -> dict[str, Any]:
    """Copy exactly the pre-Transformer parameters and leave every other weight fresh."""

    path = Path(checkpoint_path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    extra = ck["extra"]
    if extra["vocab_hash"] != vocab.hash or extra["catalog_hash"] != (0 if catalog is None else catalog.hash):
        raise ValueError("frozen-tokenizer checkpoint vocabulary/catalog does not match this run")
    source = ck["ema"]
    params = dict(net.named_parameters())
    frozen: list[str] = []
    trainable: list[str] = []
    unknown: list[str] = []
    for name in params:
        root = name.split(".", 1)[0]
        if root in TOKEN_ENCODER_ROOTS:
            frozen.append(name)
        elif root in TRAINABLE_ROOTS:
            trainable.append(name)
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(f"unclassified SpireNet parameters: {unknown[:8]}")

    manifests: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for name in frozen:
            target = params[name]
            if name not in source:
                raise KeyError(f"frozen-tokenizer source lacks {name}")
            old = source[name]
            if old.shape != target.shape:
                raise ValueError(f"{name}: source {tuple(old.shape)} != target {tuple(target.shape)}")
            target.copy_(old.to(device=target.device, dtype=target.dtype))
            target.requires_grad_(False)
            manifests[name] = {"sha256": _digest(target), "shape": list(target.shape)}

    if any(not params[name].requires_grad for name in trainable):
        raise AssertionError("a Transformer/policy parameter was unexpectedly frozen")
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frozen_parameters": len(frozen),
        "trainable_parameters": len(trainable),
        "sha256": manifests,
    }
