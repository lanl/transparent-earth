"""Evaluation-only capture and aggregation of Transformer query attention."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class AttentionBatch:
    """Context-normalized attention and token counts for one query batch.

    ``context_share`` has shape ``[query, layer, head, modality]`` and sums to
    one over modalities for every query/layer/head. ``token_count`` has shape
    ``[query, modality]``. Keeping query- and head-level values makes later
    plotting choices possible without another model forward pass.
    """

    context_share: np.ndarray
    token_count: np.ndarray

    @property
    def context_share_per_token(self) -> np.ndarray:
        counts = self.token_count[:, None, None, :]
        return np.divide(
            self.context_share,
            counts,
            out=np.zeros_like(self.context_share),
            where=counts > 0,
        )


class QueryAttentionCapture:
    """Temporarily request per-head weights from ordinary encoder forwards."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._weights: list[torch.Tensor | None] = []

    def _pre_hook(self, layer_index: int) -> Callable:
        def request_weights(module, args, kwargs):
            updated = dict(kwargs)
            updated["need_weights"] = True
            updated["average_attn_weights"] = False
            return args, updated

        return request_weights

    def _post_hook(self, layer_index: int) -> Callable:
        def retain_query_weights(module, args, kwargs, output):
            if not isinstance(output, tuple) or len(output) != 2:
                raise RuntimeError(
                    f"encoder layer {layer_index + 1} self-attention returned "
                    "an unexpected output"
                )
            weights = output[1]
            if weights is None or weights.ndim != 4:
                raise RuntimeError(
                    f"encoder layer {layer_index + 1} did not return "
                    "per-head attention weights"
                )
            if self._weights[layer_index] is not None:
                raise RuntimeError(
                    f"encoder layer {layer_index + 1} ran more than once "
                    "during one captured forward"
                )
            # Retain only the query token's attention to every key token.
            # A view would retain the entire quadratic attention allocation
            # for every layer until aggregation, despite needing just one row.
            self._weights[layer_index] = weights[:, :, -1, :].detach().clone()
            return output

        return retain_query_weights

    def __enter__(self) -> "QueryAttentionCapture":
        layers = tuple(self.model.encoder.layers)
        self._weights = [None] * len(layers)
        for layer_index, layer in enumerate(layers):
            self._handles.append(
                layer.self_attn.register_forward_pre_hook(
                    self._pre_hook(layer_index),
                    with_kwargs=True,
                )
            )
            self._handles.append(
                layer.self_attn.register_forward_hook(
                    self._post_hook(layer_index),
                    with_kwargs=True,
                )
            )
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()

    def stacked(self) -> torch.Tensor:
        missing = [index + 1 for index, value in enumerate(self._weights) if value is None]
        if missing:
            raise RuntimeError(f"attention was not captured for encoder layers {missing}")
        # [layer, query, head, key]
        return torch.stack([value for value in self._weights if value is not None])


@contextmanager
def capture_query_attention(model: torch.nn.Module) -> Iterator[QueryAttentionCapture]:
    capture = QueryAttentionCapture(model)
    with capture:
        yield capture


def aggregate_context_attention(
    query_attention: torch.Tensor,
    x_context: np.ndarray,
    y_context: np.ndarray,
    *,
    modality_count: int,
) -> AttentionBatch:
    """Normalize query attention over real context and group it by modality."""
    if query_attention.ndim != 4:
        raise ValueError("query_attention must have [layer, query, head, key] shape")
    if x_context.ndim != 3 or x_context.shape[0] != query_attention.shape[1]:
        raise ValueError("x_context shape does not match captured query attention")
    if modality_count < 1 or x_context.shape[-1] < modality_count:
        raise ValueError("invalid modality count for context feature tensor")

    context_width = x_context.shape[1]
    if query_attention.shape[-1] != context_width + 1:
        raise ValueError("captured keys do not match context plus query token")

    device = query_attention.device
    if y_context.ndim == 2:
        valid_np = y_context >= 0
    else:
        valid_np = np.all(y_context >= 0, axis=tuple(range(2, y_context.ndim)))
    valid = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
    modality_ids = torch.as_tensor(
        np.asarray(x_context[..., -modality_count:]).argmax(axis=-1),
        dtype=torch.long,
        device=device,
    )

    context_weights = query_attention[..., :context_width].float()
    context_weights = context_weights.masked_fill(~valid[None, :, None, :], 0.0)
    denominator = context_weights.sum(dim=-1, keepdim=True)
    if bool((denominator <= 0).any()):
        raise RuntimeError("a captured query has no positive context attention")
    normalized = context_weights / denominator

    layers, queries, heads, _ = normalized.shape
    grouped = torch.zeros(
        (layers, queries, heads, modality_count),
        dtype=normalized.dtype,
        device=device,
    )
    indices = modality_ids[None, :, None, :].expand(layers, queries, heads, -1)
    grouped.scatter_add_(dim=-1, index=indices, src=normalized)
    grouped = grouped.permute(1, 0, 2, 3).contiguous()

    token_count = torch.zeros(
        (queries, modality_count), dtype=torch.int32, device=device
    )
    token_count.scatter_add_(
        dim=-1,
        index=modality_ids,
        src=valid.to(torch.int32),
    )
    return AttentionBatch(
        context_share=grouped.cpu().numpy(),
        token_count=token_count.cpu().numpy(),
    )
