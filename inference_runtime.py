"""Small model-facing helpers shared by plotting, validapp, and the Python API.

Callers retain ownership of context selection and output presentation.
"""
from __future__ import annotations

import os
import numpy as np
import torch

from model import MultimodalTransformer, configured_static_text_model_kwargs
from train import configured_continuous_decoder_kwargs, periodic_mean
from value_codecs import CategoricalCodec, ContinuousBinCodec


def configure_cuda_memory_from_environment(device):
    """Optionally constrain inference workers sharing GPUs with training jobs."""
    limit = os.environ.get("TEN_EVAL_CUDA_MEMORY_LIMIT_GIB")
    if limit is None or torch.device(device).type != "cuda":
        return
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    limit = float(limit)
    reserve = float(os.environ.get("TEN_EVAL_CUDA_MIN_FREE_GIB", "8"))
    if not np.isfinite([limit, reserve]).all() or limit <= 0 or reserve < 0:
        raise ValueError("CUDA inference memory limit must be positive and reserve nonnegative")
    free, total = torch.cuda.mem_get_info(device)
    budget = int(limit * 1024 ** 3)
    if budget >= total or free < budget + reserve * 1024 ** 3:
        raise RuntimeError(f"Insufficient free memory on {device}: {free / 1024**3:.1f} GiB; "
                           f"need {limit:g} GiB budget plus {reserve:g} GiB reserve")
    torch.cuda.set_per_process_memory_fraction(budget / total, device)
    print(f"Inference memory on {device}: allocator cap {limit:g} GiB, "
          f"currently free {free / 1024**3:.1f} GiB", flush=True)


def build_inference_model(config, dataset, config_path, device):
    """Reconstruct the same architecture and nonpersistent resources as training."""
    cfg = config["model"]
    text_kwargs, _ = configured_static_text_model_kwargs(
        cfg, dataset.modality_names, config_path=str(config_path),
        row_metadata_resources=dataset.row_metadata_resources,
    )
    decoder_kwargs, _ = configured_continuous_decoder_kwargs(
        cfg, dataset.tables, config_path=str(config_path),
    )
    value_dim = dataset.max_classes
    if decoder_kwargs["categorical_context_encoder"] == "candidate_text":
        value_dim = max((t.codec.num_classes for t in dataset.tables
                         if t.spec.target_kind == "continuous"), default=1)
    return MultimodalTransformer(
        n_features=dataset.n_features, value_dim=value_dim, head_sizes=dataset.head_sizes,
        d_model=cfg.get("d_model", 128), n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 4), pe_scales=cfg.get("pe_scales", 16),
        input_normalization=cfg.get("input_normalization", "none"),
        geometry_encoding=cfg.get("geometry_encoding", "planar_lat_lon"),
        absolute_query_latitude_scope=cfg.get("absolute_query_latitude_scope", "none"),
        instance_centering=cfg.get("instance_centering", True),
        instance_rotation=cfg.get("instance_rotation", True),
        dropout=float(cfg.get("dropout", 0.1)),
        encoder_initialization=cfg.get("encoder_initialization"),
        **text_kwargs, **decoder_kwargs,
    ).to(device)


def context_metadata(dataset, selections, context_points):
    """Encode selected (modality ID, row ID) pairs, preserving token alignment."""
    resources = dataset.row_metadata_resources
    if resources is None:
        return {}
    width = resources["numeric_field_ids"].shape[1]
    ids = np.full((len(selections), context_points), -1, dtype=np.int64)
    numeric = np.full((*ids.shape, width), np.nan, dtype=np.float32)
    by_modality = {}
    for i, pairs in enumerate(selections):
        for j, (modality_id, row) in enumerate(pairs):
            by_modality.setdefault(modality_id, []).append((i, j, row))
    for modality_id, entries in by_modality.items():
        i, j, rows = np.asarray(entries, dtype=np.int64).T
        table = dataset.tables[modality_id]
        ids[i, j] = table.row_text_ids[rows]
        values = table.row_numeric_metadata[rows]
        numeric[i, j, :values.shape[1]] = values
    return {"context_row_text_ids": ids, "context_row_numeric": numeric}


@torch.inference_mode()
def predict_pmf(model, device, modality, x_context, y_context, x_query,
                *, rotation_angles_radians=None, **metadata):
    """Execute prepared inputs, forwarding all available row metadata."""
    x = torch.as_tensor(x_context, device=device)
    y = torch.as_tensor(y_context, device=device)
    q = torch.as_tensor(x_query, device=device)
    extra = {key: torch.as_tensor(value, device=device)
             for key, value in metadata.items() if value is not None}
    if rotation_angles_radians is None:
        logits = model(x, y, q, y >= 0, output_names=(modality,), **extra)[modality]
        return logits.softmax(dim=-1).cpu().numpy()
    angles = tuple(float(angle) for angle in rotation_angles_radians)
    if not angles or not np.isfinite(angles).all():
        raise ValueError("Rotation angles must be a nonempty finite sequence")
    if model.training:
        raise ValueError("Rotation ensembles require evaluation mode")
    probabilities = None
    for angle in angles:
        logits = model(x, y, q, y >= 0, output_names=(modality,),
                       geometry_rotation_radians=angle, **extra)[modality]
        pmf = logits.softmax(dim=-1)
        probabilities = pmf if probabilities is None else probabilities + pmf
    return (probabilities / len(angles)).cpu().numpy()


def interpolated_quantile(
    pmf: np.ndarray,
    codec: ContinuousBinCodec,
    probability: float,
) -> np.ndarray:
    """Invert a binned CDF, assuming uniform density within each selected bin."""
    cdf = np.cumsum(pmf, axis=-1)
    indices = np.sum(cdf < probability, axis=-1)
    indices = np.clip(indices, 0, pmf.shape[-1] - 1)
    previous = np.where(
        indices > 0,
        np.take_along_axis(cdf, np.maximum(indices - 1, 0)[..., None], axis=-1)[..., 0],
        0.0,
    )
    bin_mass = np.take_along_axis(pmf, indices[..., None], axis=-1)[..., 0]
    fraction = np.divide(
        probability - previous,
        bin_mass,
        out=np.full_like(bin_mass, 0.5, dtype=np.float64),
        where=bin_mass > 0.0,
    )
    fraction = np.clip(fraction, 0.0, 1.0)
    encoded_edges = codec.bin_edges.astype(np.float64)
    lower_edges = encoded_edges[indices]
    upper_edges = encoded_edges[indices + 1]
    encoded = lower_edges + fraction * (upper_edges - lower_edges)
    return encoded * codec.value_std + codec.value_mean


def decode_values(table, pmf: np.ndarray, *, statistic: str = "mean") -> np.ndarray:
    """Decode a PMF, preserving the caller's mean/median reporting convention."""
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be 'mean' or 'median'")
    if isinstance(table.codec, CategoricalCodec):
        return np.asarray(table.codec.categories, dtype=object)[np.asarray(pmf).argmax(-1)]
    if not isinstance(table.codec, ContinuousBinCodec):
        raise TypeError(f"unsupported codec for {table.name!r}: {type(table.codec).__name__}")
    period = table.spec.periodic_period
    if statistic == "mean":
        centers = table.codec.bin_centers
        if period is None:
            return np.asarray(pmf) @ centers
        return periodic_mean(torch.as_tensor(pmf), torch.as_tensor(centers), float(period)).numpy()
    if period is None:
        return interpolated_quantile(pmf, table.codec, 0.5)
    centers = np.remainder(table.codec.bin_centers.astype(np.float64), float(period))
    separation = np.abs(centers[:, None] - centers[None, :])
    circular_distance = np.minimum(separation, float(period) - separation)
    return centers[np.argmin(np.asarray(pmf) @ circular_distance.T, axis=-1)]
