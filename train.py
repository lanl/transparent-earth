from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    Sampler,
    Subset,
    default_collate,
)
from torch.utils.tensorboard import SummaryWriter

from badbatch.logging import (
    BadBatchWindow,
    bad_batch_logging_enabled,
    capture_rng_state,
    write_bad_batch_catalog,
)
from data import ModalityTable, MultimodalDataset
from evaluations.continuous_pit import cdf_limits, nonrandomized_ks
from h3_context import configured_h3_context_cache_path, load_h3_context_cache
from model import MultimodalTransformer, configured_static_text_model_kwargs
from modality_catalog import (
    load_configured_category_candidate_embeddings,
    load_configured_row_metadata,
)
from table_cache import (
    configured_table_cache_path,
    load_table_cache,
    materialize_rank_local_hot_arrays,
    table_cache_array_summary,
)
from spatial_index_service import (
    launch_configured_node_local_service,
    normalize_spatial_index_config,
)


GRADIENT_PARAMETER_FAMILIES = (
    "token_embedding",
    "transformer_encoder",
    "text_projection",
    "soft_context_gating",
    "row_metadata_scales",
    "shared_continuous_decoder",
    "shared_periodic_decoder",
    "periodic_value_embedding",
    "categorical_context_encoder",
    "shared_categorical_decoder",
    "task_specific_heads",
    "other",
)


def _unwrapped_parameter_name(name: str) -> str:
    """Remove wrappers added by DDP and torch.compile from a parameter name."""
    wrapper_prefixes = ("module.", "_orig_mod.")
    changed = True
    while changed:
        changed = False
        for prefix in wrapper_prefixes:
            if name.startswith(prefix):
                name = name.removeprefix(prefix)
                changed = True
    return name


def gradient_parameter_family(name: str) -> str:
    """Return the diagnostic family for a model parameter name."""
    name = _unwrapped_parameter_name(name)
    if name == "query_embed" or name.startswith("token_embed."):
        return "token_embedding"
    if name.startswith("encoder."):
        return "transformer_encoder"
    if name == "static_text_gate" or name.startswith("static_text_projection."):
        return "text_projection"
    if name.startswith("soft_context_gate."):
        return "soft_context_gating"
    if name in {"row_numeric_presence_scale", "row_numeric_missing_scale"}:
        return "row_metadata_scales"
    if name.startswith("shared_continuous_head."):
        return "shared_continuous_decoder"
    if name.startswith("shared_periodic_head."):
        return "shared_periodic_decoder"
    if name == "periodic_value_embedding":
        return "periodic_value_embedding"
    if name.startswith("categorical_context_projection."):
        return "categorical_context_encoder"
    if name.startswith("shared_categorical_"):
        return "shared_categorical_decoder"
    if name.startswith("heads."):
        return "task_specific_heads"
    return "other"


def parameters_by_family(
    model: torch.nn.Module,
) -> dict[str, list[torch.nn.Parameter]]:
    """Group model parameters once for repeated gradient diagnostics."""
    groups: dict[str, list[torch.nn.Parameter]] = {
        family: [] for family in GRADIENT_PARAMETER_FAMILIES
    }
    for name, parameter in model.named_parameters():
        groups[gradient_parameter_family(name)].append(parameter)
    return {
        family: parameters
        for family, parameters in groups.items()
        if parameters
    }


def _combined_l2_norm(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Return one float32 L2 norm using a grouped device reduction."""
    tensor_norms = torch._foreach_norm(tensors, 2.0)
    return torch.linalg.vector_norm(
        torch.stack([norm.float() for norm in tensor_norms])
    )


def gradient_norms_by_family(
    parameter_groups: dict[str, list[torch.nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Return pre-clip gradient L2 norms, including zero for inactive families."""
    norms = {}
    for family, parameters in parameter_groups.items():
        gradients = [
            parameter.grad.detach()
            for parameter in parameters
            if parameter.grad is not None
        ]
        norms[family] = (
            _combined_l2_norm(gradients)
            if gradients
            else parameters[0].new_zeros((), dtype=torch.float32)
        )
    return norms


def parameter_norms_by_family(
    parameter_groups: dict[str, list[torch.nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Return parameter L2 norms for each populated family."""
    return {
        family: _combined_l2_norm([parameter.detach() for parameter in parameters])
        for family, parameters in parameter_groups.items()
    }


def parameter_family_norms(
    model: torch.nn.Module,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return pre-clip gradient and parameter L2 norms by parameter family."""
    parameter_groups = parameters_by_family(model)
    gradient_norms = gradient_norms_by_family(parameter_groups)
    parameter_norms = parameter_norms_by_family(parameter_groups)
    return {
        family: (gradient_norm, parameter_norms[family])
        for family, gradient_norm in gradient_norms.items()
    }


def update_gradient_family_window(
    current_family_norms: dict[str, torch.Tensor],
    total_gradient_norm: torch.Tensor,
    total_window_max: torch.Tensor,
    family_window_max: dict[str, torch.Tensor],
    family_norms_at_total_max: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Accumulate independent family maxima and the worst-total-batch snapshot."""
    is_new_total_max = total_gradient_norm > total_window_max
    for family, current_norm in current_family_norms.items():
        current_norm = current_norm.detach()
        if family in family_window_max:
            family_window_max[family] = torch.maximum(
                family_window_max[family], current_norm
            )
            family_norms_at_total_max[family] = torch.where(
                is_new_total_max,
                current_norm,
                family_norms_at_total_max[family],
            )
        else:
            family_window_max[family] = current_norm
            family_norms_at_total_max[family] = current_norm

    return torch.maximum(total_window_max, total_gradient_norm)


def format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


class StartupTimer:
    def __init__(self, label: str, enabled: bool):
        self.label = label
        self.enabled = enabled
        self.start = 0.0

    def __enter__(self) -> "StartupTimer":
        self.start = time.perf_counter()
        if self.enabled:
            print(f"[startup] start {self.label}", flush=True)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.enabled:
            elapsed = time.perf_counter() - self.start
            print(f"[startup] done {self.label} elapsed={format_seconds(elapsed)}", flush=True)


def resolve_seeds(config: dict[str, Any]) -> tuple[int, int]:
    legacy_seed = int(config.get("seed", 0))
    split_seed = int(config.get("split_seed", legacy_seed))
    training_seed = int(config.get("training_seed", legacy_seed))
    return split_seed, training_seed


def configured_bool(
    config: dict[str, Any], key: str, *, default: bool
) -> bool:
    value = config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"training.{key} must be true or false")
    return value


class LearningRateSchedule:
    """Compose optional linear warmup with validation-plateau LR reductions."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: dict[str, Any] | None,
        *,
        initial_global_step: int = 0,
    ):
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("training.lr_schedule must be a mapping")
        allowed = {
            "warmup_steps",
            "warmup_start_lr",
            "warmup_start_factor",
            "plateau_factor",
            "plateau_patience",
            "plateau_threshold",
            "min_lr",
        }
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(f"unknown training.lr_schedule settings: {unknown}")

        raw_warmup_steps = config.get("warmup_steps", 0)
        if (
            not isinstance(raw_warmup_steps, int)
            or isinstance(raw_warmup_steps, bool)
            or raw_warmup_steps < 0
        ):
            raise ValueError(
                "training.lr_schedule.warmup_steps must be a non-negative integer"
            )
        self.warmup_steps = raw_warmup_steps
        self.target_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        if any(not math.isfinite(lr) or lr <= 0.0 for lr in self.target_lrs):
            raise ValueError("optimizer learning rates must be positive and finite")

        has_start_lr = "warmup_start_lr" in config
        has_start_factor = "warmup_start_factor" in config
        if has_start_lr and has_start_factor:
            raise ValueError(
                "training.lr_schedule may specify only one of warmup_start_lr "
                "and warmup_start_factor"
            )
        if self.warmup_steps == 0 and (has_start_lr or has_start_factor):
            raise ValueError(
                "warmup_start_lr/warmup_start_factor require warmup_steps > 0"
            )
        if has_start_lr:
            start_lr = config["warmup_start_lr"]
            if (
                not isinstance(start_lr, (int, float))
                or isinstance(start_lr, bool)
                or not math.isfinite(float(start_lr))
                or float(start_lr) < 0.0
            ):
                raise ValueError(
                    "training.lr_schedule.warmup_start_lr must be a "
                    "non-negative finite number"
                )
            if any(float(start_lr) > lr for lr in self.target_lrs):
                raise ValueError("warmup_start_lr must not exceed training.lr")
            self.warmup_start_factors = [
                float(start_lr) / target_lr for target_lr in self.target_lrs
            ]
        else:
            start_factor = config.get("warmup_start_factor", 0.1)
            if (
                not isinstance(start_factor, (int, float))
                or isinstance(start_factor, bool)
                or not math.isfinite(float(start_factor))
                or not 0.0 <= float(start_factor) <= 1.0
            ):
                raise ValueError(
                    "training.lr_schedule.warmup_start_factor must be in [0, 1]"
                )
            self.warmup_start_factors = [
                float(start_factor) for _ in self.target_lrs
            ]

        self.plateau_scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        if "plateau_patience" in config:
            patience = config["plateau_patience"]
            if (
                not isinstance(patience, int)
                or isinstance(patience, bool)
                or patience < 0
            ):
                raise ValueError(
                    "training.lr_schedule.plateau_patience must be a "
                    "non-negative integer"
                )
            factor = config.get("plateau_factor", 0.5)
            threshold = config.get("plateau_threshold", 0.0)
            min_lr = config.get("min_lr", 0.0)
            for key, value in (
                ("plateau_factor", factor),
                ("plateau_threshold", threshold),
                ("min_lr", min_lr),
            ):
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(
                        f"training.lr_schedule.{key} must be a finite number"
                    )
            if not 0.0 < float(factor) < 1.0:
                raise ValueError(
                    "training.lr_schedule.plateau_factor must be in (0, 1)"
                )
            if float(threshold) < 0.0:
                raise ValueError(
                    "training.lr_schedule.plateau_threshold must be non-negative"
                )
            if float(min_lr) < 0.0 or any(
                float(min_lr) >= target_lr for target_lr in self.target_lrs
            ):
                raise ValueError(
                    "training.lr_schedule.min_lr must be non-negative and "
                    "less than training.lr"
                )
            self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=float(factor),
                patience=patience,
                threshold=float(threshold),
                threshold_mode="abs",
                min_lr=float(min_lr),
            )
        elif any(
            key in config
            for key in ("plateau_factor", "plateau_threshold", "min_lr")
        ):
            raise ValueError(
                "plateau_factor/plateau_threshold/min_lr require plateau_patience"
            )

        self.optimizer = optimizer
        self.set_lr_for_completed_steps(initial_global_step)

    @property
    def enabled(self) -> bool:
        return self.warmup_steps > 0 or self.plateau_scheduler is not None

    def set_lr_for_completed_steps(self, completed_steps: int) -> None:
        if completed_steps < 0:
            raise ValueError("completed_steps must be non-negative")
        if self.warmup_steps == 0 or completed_steps > self.warmup_steps:
            return
        progress = completed_steps / self.warmup_steps
        factors = [
            start + (1.0 - start) * progress
            for start in self.warmup_start_factors
        ]
        for group, target_lr, factor in zip(
            self.optimizer.param_groups, self.target_lrs, factors
        ):
            group["lr"] = target_lr * factor

    def step_validation(self, objective_loss: float, *, completed_steps: int) -> bool:
        """Step the plateau scheduler and return whether any LR was reduced."""
        if (
            self.plateau_scheduler is None
            or completed_steps < self.warmup_steps
        ):
            return False
        before = self.current_lrs()
        self.plateau_scheduler.step(objective_loss)
        return any(after < prior for prior, after in zip(before, self.current_lrs()))

    def current_lrs(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def set_current_lrs(self, learning_rates: list[float]) -> None:
        if len(learning_rates) != len(self.optimizer.param_groups):
            raise ValueError("learning rate count must match optimizer parameter groups")
        for group, learning_rate in zip(
            self.optimizer.param_groups, learning_rates
        ):
            group["lr"] = float(learning_rate)

    def state_dict(self) -> dict[str, Any]:
        return {
            "plateau_scheduler": (
                self.plateau_scheduler.state_dict()
                if self.plateau_scheduler is not None
                else None
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        plateau_state = state_dict.get("plateau_scheduler")
        if (plateau_state is None) != (self.plateau_scheduler is None):
            raise ValueError(
                "checkpoint learning-rate schedule does not match the configuration"
            )
        if self.plateau_scheduler is not None:
            self.plateau_scheduler.load_state_dict(plateau_state)


class AdaptiveQuerySampling:
    """Attenuate task query frequency and training loss after a plateau."""

    def __init__(
        self,
        config: dict[str, Any] | bool | None,
        modality_names: list[str] | tuple[str, ...],
        *,
        default_patience: int,
        fixed_modalities: list[str] | tuple[str, ...] = (),
    ):
        if config is None or config is False:
            self.enabled = False
            config = {}
        else:
            self.enabled = True
            if config is True:
                config = {}
        if not isinstance(config, dict):
            raise ValueError(
                "training.adaptive_query_sampling must be a mapping or boolean"
            )
        allowed = {
            "enabled",
            "patience",
            "factor",
            "min_multiplier",
            "loss_factor",
            "min_loss_multiplier",
        }
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(
                "unknown training.adaptive_query_sampling settings: "
                f"{unknown}"
            )
        configured_enabled = config.get("enabled", self.enabled)
        if not isinstance(configured_enabled, bool):
            raise ValueError(
                "training.adaptive_query_sampling.enabled must be true or false"
            )
        self.enabled = configured_enabled

        patience = config.get("patience", default_patience)
        if (
            not isinstance(patience, int)
            or isinstance(patience, bool)
            or patience <= 0
        ):
            raise ValueError(
                "training.adaptive_query_sampling.patience must be a "
                "positive integer"
            )
        factor = config.get("factor", 0.5)
        if (
            not isinstance(factor, (int, float))
            or isinstance(factor, bool)
            or not math.isfinite(float(factor))
            or not 0.0 < float(factor) < 1.0
        ):
            raise ValueError(
                "training.adaptive_query_sampling.factor must be in (0, 1)"
            )
        min_multiplier = config.get("min_multiplier", 0.125)
        if (
            not isinstance(min_multiplier, (int, float))
            or isinstance(min_multiplier, bool)
            or not math.isfinite(float(min_multiplier))
            or not 0.0 < float(min_multiplier) <= 1.0
        ):
            raise ValueError(
                "training.adaptive_query_sampling.min_multiplier must be in "
                "(0, 1]"
            )

        self.modality_names = tuple(modality_names)
        if len(set(self.modality_names)) != len(self.modality_names):
            raise ValueError("adaptive query sampling modality names must be unique")
        self.fixed_modalities = frozenset(fixed_modalities)
        unknown_fixed = sorted(self.fixed_modalities - set(self.modality_names))
        if unknown_fixed:
            raise ValueError(
                "adaptive query sampling fixed modalities are unknown: "
                f"{unknown_fixed}"
            )
        self.patience = patience
        self.factor = float(factor)
        self.min_multiplier = float(min_multiplier)
        loss_factor = config.get("loss_factor", 1.0)
        if (
            not isinstance(loss_factor, (int, float))
            or isinstance(loss_factor, bool)
            or not math.isfinite(float(loss_factor))
            or not 0.0 < float(loss_factor) <= 1.0
        ):
            raise ValueError(
                "training.adaptive_query_sampling.loss_factor must be in "
                "(0, 1]"
            )
        min_loss_multiplier = config.get("min_loss_multiplier", 1.0)
        if (
            not isinstance(min_loss_multiplier, (int, float))
            or isinstance(min_loss_multiplier, bool)
            or not math.isfinite(float(min_loss_multiplier))
            or not 0.0 < float(min_loss_multiplier) <= 1.0
        ):
            raise ValueError(
                "training.adaptive_query_sampling.min_loss_multiplier must be "
                "in (0, 1]"
            )
        self.loss_factor = float(loss_factor)
        self.min_loss_multiplier = float(min_loss_multiplier)
        self.best_losses = {
            name: float("inf") for name in self.modality_names
        }
        self.epochs_without_improvement = {
            name: 0 for name in self.modality_names
        }
        self.multipliers = {name: 1.0 for name in self.modality_names}
        self.loss_multipliers = {
            name: 1.0 for name in self.modality_names
        }

    def step(
        self,
        metrics: dict[str, float],
        eligible_modalities: list[str] | tuple[str, ...],
    ) -> list[tuple[str, float, float, float, float]]:
        """Update patience and return query/loss multiplier reductions."""
        if not self.enabled:
            return []
        changes = []
        for name in eligible_modalities:
            if name not in self.multipliers:
                raise KeyError(f"unknown adaptive query modality {name!r}")
            if name in self.fixed_modalities:
                continue
            count = float(metrics.get(f"{name}/count", 0.0))
            if count <= 0.0:
                continue
            loss = float(metrics[f"{name}/objective_loss"])
            if not math.isfinite(loss):
                raise ValueError(
                    f"{name}: adaptive query sampling objective must be finite"
                )
            if loss < self.best_losses[name]:
                self.best_losses[name] = loss
                self.epochs_without_improvement[name] = 0
                continue

            without_improvement = self.epochs_without_improvement[name] + 1
            if without_improvement < self.patience:
                self.epochs_without_improvement[name] = without_improvement
                continue

            old_multiplier = self.multipliers[name]
            new_multiplier = max(
                self.min_multiplier, old_multiplier * self.factor
            )
            old_loss_multiplier = self.loss_multipliers[name]
            new_loss_multiplier = max(
                self.min_loss_multiplier,
                old_loss_multiplier * self.loss_factor,
            )
            self.epochs_without_improvement[name] = 0
            if (
                new_multiplier < old_multiplier
                or new_loss_multiplier < old_loss_multiplier
            ):
                self.multipliers[name] = new_multiplier
                self.loss_multipliers[name] = new_loss_multiplier
                changes.append(
                    (
                        name,
                        old_multiplier,
                        new_multiplier,
                        old_loss_multiplier,
                        new_loss_multiplier,
                    )
                )
        return changes

    def multiplier_array(
        self, modality_names: list[str] | tuple[str, ...]
    ) -> np.ndarray:
        return np.asarray(
            [self.multipliers[name] for name in modality_names],
            dtype=np.float64,
        )

    def loss_multiplier_array(
        self, modality_names: list[str] | tuple[str, ...]
    ) -> np.ndarray:
        return np.asarray(
            [self.loss_multipliers[name] for name in modality_names],
            dtype=np.float64,
        )

    @property
    def scales_training_loss(self) -> bool:
        return self.enabled and (
            self.loss_factor < 1.0 or self.min_loss_multiplier < 1.0
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_losses": dict(self.best_losses),
            "epochs_without_improvement": dict(
                self.epochs_without_improvement
            ),
            "multipliers": dict(self.multipliers),
            "loss_multipliers": dict(self.loss_multipliers),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        expected = set(self.modality_names)
        for field in ("best_losses", "epochs_without_improvement", "multipliers"):
            values = state_dict.get(field)
            if not isinstance(values, dict) or set(values) != expected:
                raise ValueError(
                    f"adaptive query sampling checkpoint {field} does not "
                    "match configured modalities"
                )
        best_losses = {
            name: float(state_dict["best_losses"][name])
            for name in self.modality_names
        }
        counters = {
            name: int(state_dict["epochs_without_improvement"][name])
            for name in self.modality_names
        }
        multipliers = {
            name: float(state_dict["multipliers"][name])
            for name in self.modality_names
        }
        checkpoint_loss_multipliers = state_dict.get("loss_multipliers")
        if checkpoint_loss_multipliers is None:
            # V36 checkpoints predate adaptive training-loss multipliers.
            loss_multipliers = {
                name: 1.0 for name in self.modality_names
            }
        elif (
            not isinstance(checkpoint_loss_multipliers, dict)
            or set(checkpoint_loss_multipliers) != expected
        ):
            raise ValueError(
                "adaptive query sampling checkpoint loss_multipliers does not "
                "match configured modalities"
            )
        else:
            loss_multipliers = {
                name: float(checkpoint_loss_multipliers[name])
                for name in self.modality_names
            }
        if any(
            not math.isfinite(loss) and loss != float("inf")
            for loss in best_losses.values()
        ):
            raise ValueError(
                "adaptive query sampling checkpoint contains invalid best losses"
            )
        if any(counter < 0 for counter in counters.values()):
            raise ValueError(
                "adaptive query sampling checkpoint contains negative counters"
            )
        if any(
            not math.isfinite(multiplier)
            or not self.min_multiplier <= multiplier <= 1.0
            for multiplier in multipliers.values()
        ):
            raise ValueError(
                "adaptive query sampling checkpoint contains invalid multipliers"
            )
        if any(
            not math.isfinite(multiplier)
            or not self.min_loss_multiplier <= multiplier <= 1.0
            for multiplier in loss_multipliers.values()
        ):
            raise ValueError(
                "adaptive query sampling checkpoint contains invalid loss "
                "multipliers"
            )
        self.best_losses = best_losses
        self.epochs_without_improvement = counters
        self.multipliers = multipliers
        self.loss_multipliers = loss_multipliers
        # A full-state branch may intentionally pin a modality that had
        # already been attenuated. Preserve every other task's state while
        # restoring the configured fixed task to its neutral multiplier.
        for name in self.fixed_modalities:
            self.epochs_without_improvement[name] = 0
            self.multipliers[name] = 1.0
            self.loss_multipliers[name] = 1.0

    def reset_modalities(self, modality_names: Iterable[str]) -> None:
        """Restart plateau tracking after a branch changes task objectives."""
        unknown = sorted(set(modality_names) - set(self.modality_names))
        if unknown:
            raise ValueError(
                "cannot reset adaptive query sampling for unknown modalities: "
                f"{unknown}"
            )
        for name in modality_names:
            self.best_losses[name] = float("inf")
            self.epochs_without_improvement[name] = 0
            self.multipliers[name] = 1.0
            self.loss_multipliers[name] = 1.0


def validate_query_start_epochs(config: dict[str, Any]) -> None:
    """Validate zero-based per-modality query activation epochs."""
    train_cfg = config["training"]
    epochs = int(train_cfg["epochs"])
    if epochs <= 0:
        raise ValueError("training.epochs must be positive")
    allow_after_training = configured_bool(
        train_cfg, "allow_query_start_after_training", default=False
    )
    query_modalities = config.get("data", {}).get("query_modalities")
    allowed = None if query_modalities is None else set(query_modalities)
    active_at_start = []
    beyond_training = []
    for spec in config["data"]["modalities"]:
        name = str(spec["name"])
        if allowed is not None and name not in allowed:
            continue
        start = spec.get("query_start_epoch", 0)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(
                f"{name}: query_start_epoch must be a non-negative integer"
            )
        query_weight = float(spec.get("query_weight", 1.0))
        if query_weight > 0.0 and start == 0:
            active_at_start.append(name)
        if query_weight > 0.0 and start >= epochs:
            beyond_training.append((name, start))
    if not active_at_start:
        raise ValueError(
            "at least one positive-weight training query modality must have "
            "query_start_epoch=0"
        )
    if beyond_training and not allow_after_training:
        preview = ", ".join(
            f"{name}={start}" for name, start in beyond_training[:5]
        )
        if len(beyond_training) > 5:
            preview += f", ... ({len(beyond_training)} total)"
        raise ValueError(
            "query_start_epoch at or beyond training.epochs disables target "
            f"training for that modality ({preview}); set "
            "training.allow_query_start_after_training: true to acknowledge "
            "intentional zero-shot evaluation"
        )


def modality_uses_task_specific_head(
    table: ModalityTable, model_config: dict[str, Any]
) -> bool:
    if table.spec.target_kind == "categorical":
        return model_config.get("categorical_decoder", "task_specific") == "task_specific"
    if table.spec.periodic_period is not None:
        return model_config.get("periodic_decoder", "task_specific") == "task_specific"
    return model_config.get("continuous_decoder", "task_specific") == "task_specific"


def configured_continuous_decoder_kwargs(
    model_config: dict[str, Any],
    tables: list[ModalityTable],
    *,
    config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    decoder = str(model_config.get("continuous_decoder", "task_specific"))
    if decoder not in {"task_specific", "shared_discrete"}:
        raise ValueError(
            "model.continuous_decoder must be 'task_specific' or 'shared_discrete'"
        )
    shared_names: tuple[str, ...] = ()
    if decoder == "shared_discrete":
        shared_names = tuple(
            table.name
            for table in tables
            if table.spec.target_kind == "continuous"
            and table.spec.periodic_period is None
        )
        if not shared_names:
            raise ValueError(
                "model.continuous_decoder='shared_discrete' requires at least one "
                "nonperiodic continuous modality"
            )
    periodic_decoder = str(model_config.get("periodic_decoder", "task_specific"))
    if periodic_decoder not in {"task_specific", "shared_discrete"}:
        raise ValueError(
            "model.periodic_decoder must be 'task_specific' or 'shared_discrete'"
        )
    shared_periodic_names: tuple[str, ...] = ()
    if periodic_decoder == "shared_discrete":
        shared_periodic_names = tuple(
            table.name
            for table in tables
            if table.spec.target_kind == "continuous"
            and table.spec.periodic_period is not None
        )
        if not shared_periodic_names:
            raise ValueError(
                "model.periodic_decoder='shared_discrete' requires at least one "
                "periodic modality"
            )
    categorical_decoder = str(
        model_config.get("categorical_decoder", "task_specific")
    )
    if categorical_decoder not in {"task_specific", "shared_candidate"}:
        raise ValueError(
            "model.categorical_decoder must be 'task_specific' or 'shared_candidate'"
        )
    raw_context_encoders = model_config.get("context_value_encoders", {})
    if not isinstance(raw_context_encoders, dict):
        raise ValueError("model.context_value_encoders must be a mapping")
    unknown_context_encoders = set(raw_context_encoders) - {"categorical"}
    if unknown_context_encoders:
        raise ValueError(
            "unknown model.context_value_encoders keys: "
            f"{sorted(unknown_context_encoders)}"
        )
    categorical_context_encoder = str(
        raw_context_encoders.get("categorical", "shared_index")
    )
    if categorical_context_encoder not in {"shared_index", "candidate_text"}:
        raise ValueError(
            "model.context_value_encoders.categorical must be 'shared_index' "
            "or 'candidate_text'"
        )
    separate_periodic_value_embedding = model_config.get(
        "separate_periodic_value_embedding", False
    )
    if not isinstance(separate_periodic_value_embedding, bool):
        raise ValueError(
            "model.separate_periodic_value_embedding must be true or false"
        )

    categorical_tables = [
        table for table in tables if table.spec.target_kind == "categorical"
    ]
    periodic_context_names: tuple[str, ...] = ()
    if separate_periodic_value_embedding:
        periodic_context_names = tuple(
            table.name
            for table in tables
            if table.spec.target_kind == "continuous"
            and table.spec.periodic_period is not None
        )
        if not periodic_context_names:
            raise ValueError(
                "model.separate_periodic_value_embedding=true requires at least "
                "one periodic modality"
            )
    shared_categorical_names: tuple[str, ...] = ()
    categorical_context_names: tuple[str, ...] = ()
    categorical_candidate_embeddings = None
    normalize_projected_categorical_candidates = False
    categorical_settings: dict[str, Any] = {}
    if categorical_decoder == "shared_candidate":
        if not categorical_tables:
            raise ValueError(
                "model.categorical_decoder='shared_candidate' requires at least one "
                "categorical modality"
            )
        shared_categorical_names = tuple(table.name for table in categorical_tables)
    if categorical_context_encoder == "candidate_text":
        if not categorical_tables:
            raise ValueError(
                "model.context_value_encoders.categorical='candidate_text' "
                "requires at least one categorical modality"
            )
        categorical_context_names = tuple(table.name for table in categorical_tables)

    if shared_categorical_names or categorical_context_names:
        categories_by_modality = {
            table.name: tuple(table.codec.categories) for table in categorical_tables
        }
        (
            categorical_candidate_embeddings,
            categorical_settings,
        ) = load_configured_category_candidate_embeddings(
            model_config,
            categories_by_modality,
            config_path=config_path,
        )
    if shared_categorical_names:
        category_candidates_config = model_config["category_candidates"]
        projected_normalization = str(
            category_candidates_config.get(
                "projected_candidate_normalization", "none"
            )
        )
        if projected_normalization not in {"none", "l2"}:
            raise ValueError(
                "model.category_candidates.projected_candidate_normalization must "
                "be 'none' or 'l2'"
            )
        normalize_projected_categorical_candidates = (
            projected_normalization == "l2"
        )
        categorical_settings["projected_candidate_normalization"] = (
            projected_normalization
        )
    return (
        {
            "continuous_decoder": decoder,
            "shared_continuous_names": shared_names,
            "periodic_decoder": periodic_decoder,
            "shared_periodic_names": shared_periodic_names,
            "categorical_decoder": categorical_decoder,
            "shared_categorical_names": shared_categorical_names,
            "categorical_context_encoder": categorical_context_encoder,
            "categorical_context_names": categorical_context_names,
            "separate_periodic_value_embedding": (
                separate_periodic_value_embedding
            ),
            "periodic_context_names": periodic_context_names,
            "categorical_candidate_embeddings": categorical_candidate_embeddings,
            "normalize_projected_categorical_candidates": (
                normalize_projected_categorical_candidates
            ),
        },
        {
            "type": decoder,
            "shared_modalities": shared_names,
            "periodic_type": periodic_decoder,
            "shared_periodic_modalities": shared_periodic_names,
            "categorical_type": categorical_decoder,
            "shared_categorical_modalities": shared_categorical_names,
            "categorical_context_encoder": categorical_context_encoder,
            "categorical_context_modalities": categorical_context_names,
            "separate_periodic_value_embedding": (
                separate_periodic_value_embedding
            ),
            "periodic_context_modalities": periodic_context_names,
            "category_candidates": categorical_settings,
        },
    )


def resolve_batch_sizes(train_cfg: dict[str, Any], world_size: int) -> tuple[int, int]:
    """Return per-process training and evaluation batch sizes."""
    if world_size <= 0:
        raise ValueError("world_size must be positive")

    has_local = "batch_size" in train_cfg
    has_global = "global_batch_size" in train_cfg
    if has_local == has_global:
        raise ValueError(
            "training must define exactly one of batch_size or global_batch_size"
        )

    configured_batch_size = int(
        train_cfg["global_batch_size"] if has_global else train_cfg["batch_size"]
    )
    if configured_batch_size <= 0:
        raise ValueError("training batch size must be positive")

    if has_global:
        if configured_batch_size % world_size:
            raise ValueError(
                f"training.global_batch_size ({configured_batch_size}) must be "
                f"divisible by world_size ({world_size})"
            )
        train_batch_size = configured_batch_size // world_size
    else:
        train_batch_size = configured_batch_size

    eval_batch_size = int(train_cfg.get("eval_batch_size", configured_batch_size))
    if eval_batch_size <= 0:
        raise ValueError("training.eval_batch_size must be positive")
    return train_batch_size, eval_batch_size


def configure_float32_matmul_precision(train_cfg: dict[str, Any]) -> str:
    configured = train_cfg.get("float32_matmul_precision")
    if configured is None:
        return torch.get_float32_matmul_precision()
    if not isinstance(configured, str) or configured not in {
        "highest",
        "high",
        "medium",
    }:
        raise ValueError(
            "training.float32_matmul_precision must be one of "
            "'highest', 'high', or 'medium'"
        )
    torch.set_float32_matmul_precision(configured)
    return configured


def ddp_setup() -> tuple[bool, int, int, torch.device]:
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, device

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, torch.device("cuda", local_rank)


class PositionedSampler(Sampler[tuple[int, int]]):
    """Attach a unique global draw position to each sampler-produced index."""

    def __init__(
        self,
        sampler: Sampler[int],
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("invalid rank/world_size for positioned sampler")
        self.sampler = sampler
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        for local_position, sample_index in enumerate(self.sampler):
            yield (
                int(sample_index),
                local_position * self.world_size + self.rank,
            )

    def __len__(self) -> int:
        return len(self.sampler)

    def set_epoch(self, epoch: int) -> None:
        set_epoch = getattr(self.sampler, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)


def build_train_dataset(
    config: dict[str, Any],
    *,
    diagnostics: bool = True,
    config_path: str | Path | None = None,
    use_table_cache: bool = True,
    use_h3_context_cache: bool = True,
    prebuild_context_trees: bool = True,
    return_training_provenance: bool = False,
) -> MultimodalDataset:
    data_cfg = config["data"]
    spatial_index_backend = normalize_spatial_index_config(data_cfg)["backend"]
    split_seed, training_seed = resolve_seeds(config)
    row_metadata_resources = load_configured_row_metadata(
        config["model"], data_cfg["modalities"], config_path=config_path
    )
    preloaded_tables = None
    cache_path = (
        configured_table_cache_path(config, config_path=config_path)
        if use_table_cache
        else None
    )
    if cache_path is not None:
        preloaded_tables = load_table_cache(
            cache_path, config, row_metadata_resources
        )
        cache_cfg = data_cfg.get("table_cache")
        rank_local_hot_arrays = not isinstance(cache_cfg, dict) or cache_cfg.get(
            "rank_local_hot_arrays", True
        )
        rank_local_bytes = (
            materialize_rank_local_hot_arrays(preloaded_tables)
            if rank_local_hot_arrays
            else 0
        )
        if diagnostics:
            summary = table_cache_array_summary(preloaded_tables)
            print(
                "[data] loaded table cache "
                f"path={cache_path} arrays={summary['array_count']} "
                f"array_gib={summary['array_bytes'] / 1024**3:.3f} "
                f"mmap_arrays={summary['mmap_count']} "
                f"mmap_gib={summary['mmap_bytes'] / 1024**3:.3f} "
                f"rank_local_hot_gib={rank_local_bytes / 1024**3:.3f}",
                flush=True,
            )
    h3_context_index = None
    h3_cache_path = (
        configured_h3_context_cache_path(config, config_path=config_path)
        if use_h3_context_cache
        else None
    )
    if h3_cache_path is not None:
        h3_context_index = load_h3_context_cache(
            h3_cache_path, config, row_metadata_resources
        )
        if diagnostics:
            print(f"[data] loaded H3 context cache path={h3_cache_path}", flush=True)
    return MultimodalDataset(
        modality_specs=data_cfg["modalities"],
        split="train",
        samples_per_epoch=data_cfg.get("train_samples_per_epoch", 100_000),
        context_points=data_cfg.get("context_points"),
        context_points_per_modality=data_cfg.get("context_points_per_modality"),
        target_context_points=data_cfg.get("target_context_points"),
        train_fraction=data_cfg.get("train_fraction", 0.9),
        split_kind=data_cfg.get("split_kind", "block"),
        context_splits=data_cfg.get("train_context_splits", ["train"]),
        context_policy=data_cfg.get("train_context_policy", "full"),
        query_modalities=data_cfg.get("query_modalities"),
        query_weight_alpha=data_cfg.get("query_weight_alpha", 0.0),
        always_global_context=data_cfg.get("always_global_context", False),
        block_split_fractions=data_cfg.get("block_split_fractions"),
        block_size_degrees=data_cfg.get("block_size_degrees", 1.0),
        test_rectangle=data_cfg.get("test_rectangle"),
        modality_drop_prob=data_cfg.get("modality_drop_prob", 0.25),
        target_modality_drop_prob=data_cfg.get("target_modality_drop_prob"),
        random_global_context_prob=data_cfg.get("random_global_context_prob", 0.0),
        random_global_exclude_query_location=data_cfg.get(
            "random_global_exclude_query_location", False
        ),
        h3_context_config=(
            data_cfg.get("h3_context") if use_h3_context_cache else None
        ),
        h3_context_index=h3_context_index,
        local_context_pool_multiplier=data_cfg.get("local_context_pool_multiplier", 1),
        local_context_selection_probs=data_cfg.get("local_context_selection_probs"),
        target_local_context_selection_probs=data_cfg.get("target_local_context_selection_probs"),
        seed=training_seed,
        split_seed=split_seed,
        preloaded_tables=preloaded_tables,
        diagnostics=diagnostics,
        dataloader_diagnostics_every=data_cfg.get("dataloader_diagnostics_every", 0),
        row_metadata_resources=row_metadata_resources,
        prebuild_context_trees=prebuild_context_trees,
        depth_normalization_clip=data_cfg.get("depth_normalization_clip"),
        return_training_provenance=return_training_provenance,
        query_row_sampling=data_cfg.get(
            "query_row_sampling", "with_replacement"
        ),
        target_context_groups=data_cfg.get("target_context_groups"),
        spatial_index_backend=spatial_index_backend,
    )


def build_eval_dataset(
    config: dict[str, Any],
    *,
    query_split: str,
    context_splits: list[str],
    context_policy: str,
    preloaded_tables: list[ModalityTable] | None = None,
    row_metadata_resources: dict[str, Any] | None = None,
    diagnostics: bool = True,
    use_validation_context_policies: bool = False,
) -> MultimodalDataset:
    data_cfg = config["data"]
    spatial_index_backend = normalize_spatial_index_config(data_cfg)["backend"]
    eval_cfg = config.get("eval", {})
    split_seed, _training_seed = resolve_seeds(config)
    return MultimodalDataset(
        modality_specs=data_cfg["modalities"],
        split=query_split,
        samples_per_epoch=eval_cfg.get("samples", data_cfg.get("val_samples", 10_000)),
        context_points=data_cfg.get("context_points"),
        context_points_per_modality=eval_cfg.get(
            "context_points_per_modality", data_cfg.get("context_points_per_modality")
        ),
        target_context_points=eval_cfg.get(
            "target_context_points", data_cfg.get("target_context_points")
        ),
        train_fraction=data_cfg.get("train_fraction", 0.9),
        split_kind="block",
        context_splits=context_splits,
        context_policy=context_policy,
        query_modalities=eval_cfg.get("query_modalities", data_cfg.get("query_modalities")),
        query_weight_alpha=data_cfg.get("query_weight_alpha", 0.0),
        always_global_context=data_cfg.get("always_global_context", False),
        block_split_fractions=data_cfg.get("block_split_fractions"),
        block_size_degrees=data_cfg.get("block_size_degrees", 1.0),
        test_rectangle=data_cfg.get("test_rectangle"),
        modality_drop_prob=0.0,
        local_context_pool_multiplier=1,
        seed=split_seed,
        split_seed=split_seed,
        preloaded_tables=preloaded_tables,
        diagnostics=diagnostics,
        dataloader_diagnostics_every=eval_cfg.get(
            "dataloader_diagnostics_every",
            data_cfg.get("eval_dataloader_diagnostics_every", 0),
        ),
        row_metadata_resources=(
            row_metadata_resources
            if row_metadata_resources is not None
            else load_configured_row_metadata(config["model"], data_cfg["modalities"])
        ),
        depth_normalization_clip=data_cfg.get("depth_normalization_clip"),
        target_context_groups=data_cfg.get("target_context_groups"),
        use_validation_context_policies=use_validation_context_policies,
        spatial_index_backend=spatial_index_backend,
    )


def unpack_model_batch(batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    if len(batch) == 7:
        return (*batch, None, None, None, None)
    if len(batch) == 11:
        return batch
    raise ValueError(f"unexpected dataset batch length {len(batch)}")


def unpack_training_batch(
    batch: tuple[torch.Tensor, ...],
    *,
    expect_provenance: bool,
) -> tuple[torch.Tensor | None, ...]:
    """Normalize training batches with optional row metadata and provenance."""
    if not expect_provenance and len(batch) in {7, 11}:
        return (*unpack_model_batch(batch), None, None, None, None, None, None)
    if expect_provenance and len(batch) == 13:
        return (*unpack_model_batch(batch[:7]), *batch[9:], *batch[7:9])
    if expect_provenance and len(batch) == 17:
        return (*batch[:11], *batch[13:], *batch[11:13])
    raise ValueError(f"unexpected training dataset batch length {len(batch)}")


def modality_grouped_collate(
    samples: list[tuple[torch.Tensor, ...]],
) -> tuple[torch.Tensor, ...]:
    """Collate training samples contiguously by their target modality."""
    samples.sort(key=lambda sample: int(sample[4]))
    return default_collate(samples)


def contiguous_modality_groups(
    target_modality: torch.Tensor,
) -> tuple[tuple[int, int, int], ...]:
    """Return CPU-known ``(modality_id, start, end)`` slices for a sorted batch."""
    if target_modality.device.type != "cpu":
        raise ValueError("target_modality groups must be derived before CUDA transfer")
    if target_modality.ndim != 1:
        raise ValueError("target_modality must be one-dimensional")
    modality_ids, counts = torch.unique_consecutive(
        target_modality,
        return_counts=True,
    )
    out_of_order = modality_ids[1:] <= modality_ids[:-1]
    if modality_ids.numel() > 1 and bool(out_of_order.any()):
        raise ValueError("target_modality must be sorted into contiguous groups")
    groups = []
    start = 0
    for modality_id, count in zip(
        modality_ids.tolist(), counts.tolist(), strict=True
    ):
        end = start + int(count)
        groups.append((int(modality_id), start, end))
        start = end
    return tuple(groups)


def build_eval_datasets(
    config: dict[str, Any],
    *,
    preloaded_tables: list[ModalityTable] | None = None,
    row_metadata_resources: dict[str, Any] | None = None,
    diagnostics: bool = True,
) -> dict[str, MultimodalDataset]:
    eval_cfg = config.get("eval", {})
    query_split = eval_cfg.get("query_split", "val")
    benchmarks: dict[str, dict[str, Any]] = {
        "blocked_full_context": {
            "context_splits": ["train", query_split],
            "context_policy": "full",
        },
        "blocked_no_target_context": {
            "context_splits": ["train", query_split],
            "context_policy": "no_target",
        },
        "blocked_target_only_context": {
            "context_splits": ["train", query_split],
            "context_policy": "target_only",
        },
        "blocked_configured_context": {
            "context_splits": ["train", query_split],
            "context_policy": "full",
            "use_validation_context_policies": True,
        },
    }
    if eval_cfg.get("include_no_local_context", False):
        benchmarks["blocked_no_local_context"] = {
            "context_splits": ["train"],
            "context_policy": eval_cfg.get("no_local_context_policy", "full"),
        }
    custom_benchmarks = eval_cfg.get("benchmarks", {})
    if not isinstance(custom_benchmarks, dict):
        raise TypeError("eval.benchmarks must be a mapping")
    benchmarks.update(custom_benchmarks)
    enabled = eval_cfg.get("enabled_benchmarks")
    if enabled is not None:
        if (
            not isinstance(enabled, list)
            or not enabled
            or any(not isinstance(name, str) for name in enabled)
        ):
            raise TypeError(
                "eval.enabled_benchmarks must be a non-empty list of names"
            )
        if len(set(enabled)) != len(enabled):
            raise ValueError("eval.enabled_benchmarks must not contain duplicates")
        unknown = sorted(set(enabled) - set(benchmarks))
        if unknown:
            raise ValueError(f"unknown eval.enabled_benchmarks: {unknown}")
        benchmarks = {name: benchmarks[name] for name in enabled}
    return {
        name: build_eval_dataset(
            config,
            query_split=raw.get("query_split", query_split),
            context_splits=list(raw.get("context_splits", ["train", query_split])),
            context_policy=raw.get("context_policy", "full"),
            use_validation_context_policies=raw.get(
                "use_validation_context_policies", False
            ),
            preloaded_tables=preloaded_tables,
            row_metadata_resources=row_metadata_resources,
            diagnostics=diagnostics,
        )
        for name, raw in benchmarks.items()
    }


def continuous_expected_value(
    logits: torch.Tensor,
    table: ModalityTable,
) -> torch.Tensor:
    centers = torch.as_tensor(table.codec.bin_centers, dtype=logits.dtype, device=logits.device)
    pmf = logits.softmax(dim=-1)
    if table.spec.periodic_period is not None:
        return periodic_mean(pmf, centers, table.spec.periodic_period)
    return pmf @ centers


def _loss_value_transform(values: torch.Tensor, table: ModalityTable) -> torch.Tensor:
    transform = getattr(table.spec, "loss_value_transform", "identity")
    if transform == "identity":
        return values
    if transform == "pow10":
        return torch.pow(torch.as_tensor(10.0, dtype=values.dtype, device=values.device), values)
    raise ValueError(f"{table.name}: unsupported loss_value_transform {transform!r}")


def continuous_loss_expected_value(
    logits: torch.Tensor,
    table: ModalityTable,
) -> torch.Tensor:
    """Distribution mean after mapping bin values into the configured loss space."""
    if table.spec.periodic_period is not None:
        # Non-identity loss transforms are rejected for periodic modalities.
        # Preserve the circular mean used by the existing MAE/MSE path.
        return continuous_expected_value(logits, table)
    centers = torch.as_tensor(
        table.codec.bin_centers,
        dtype=logits.dtype,
        device=logits.device,
    )
    transformed_centers = _loss_value_transform(centers, table)
    return logits.softmax(dim=-1) @ transformed_centers


def continuous_quantile_value(
    logits: torch.Tensor,
    table: ModalityTable,
    quantile: float,
) -> torch.Tensor:
    """Piecewise-linear quantile of a binned predictive distribution."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between zero and one")
    if table.spec.periodic_period is not None:
        raise ValueError("continuous quantiles are not defined for periodic targets")
    encoded_edges = torch.as_tensor(
        table.codec.bin_edges,
        dtype=torch.float32,
        device=logits.device,
    )
    edges = encoded_edges * float(table.codec.value_std) + float(
        table.codec.value_mean
    )
    if edges.numel() != logits.shape[-1] + 1:
        raise ValueError("bin edge count must be one greater than the logits width")
    pmf = logits.float().softmax(dim=-1)
    cdf = pmf.cumsum(dim=-1)
    selected = (cdf >= quantile).to(torch.int64).argmax(dim=-1)
    cdf_before = torch.cat([torch.zeros_like(cdf[..., :1]), cdf[..., :-1]], dim=-1)
    before = cdf_before.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
    mass = pmf.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
    fraction = ((quantile - before) / mass.clamp_min(torch.finfo(pmf.dtype).eps)).clamp(
        0.0, 1.0
    )
    lower = edges[selected]
    upper = edges[selected + 1]
    return lower + fraction * (upper - lower)


def two_hot_cross_entropy(
    logits: torch.Tensor,
    raw_targets: torch.Tensor,
    bin_centers: np.ndarray,
    periodic_period: float | None = None,
) -> torch.Tensor:
    """Cross entropy against linear interpolation over adjacent bin centers."""
    centers = torch.as_tensor(bin_centers, dtype=torch.float32, device=logits.device)
    if centers.numel() != logits.shape[-1]:
        raise ValueError("bin center count must match the logits class dimension")
    if centers.numel() == 1:
        return -F.log_softmax(logits, dim=-1)[..., 0]

    raw = raw_targets.to(dtype=torch.float32)
    interpolation_centers = centers
    interpolation_raw = raw
    max_upper = centers.numel() - 1
    if periodic_period is not None:
        period = float(periodic_period)
        if not np.isfinite(period) or period <= 0.0:
            raise ValueError("periodic_period must be finite and positive")
        interpolation_raw = torch.remainder(raw, period)
        interpolation_raw = torch.where(
            interpolation_raw < centers[0],
            interpolation_raw + period,
            interpolation_raw,
        )
        interpolation_centers = torch.cat([centers, centers[:1] + period])
        max_upper = centers.numel()
    upper = torch.searchsorted(interpolation_centers, interpolation_raw.contiguous())
    upper = upper.clamp(1, max_upper)
    lower = upper - 1
    lower_center = interpolation_centers[lower]
    upper_center = interpolation_centers[upper]
    width = upper_center - lower_center
    upper_weight = torch.where(
        width > 0,
        (interpolation_raw - lower_center)
        / width.clamp_min(torch.finfo(width.dtype).eps),
        torch.zeros_like(raw),
    )
    upper_weight = upper_weight.clamp(0.0, 1.0)
    lower_weight = 1.0 - upper_weight

    log_probs = F.log_softmax(logits, dim=-1)
    lower_ids = torch.remainder(lower, centers.numel())
    upper_ids = torch.remainder(upper, centers.numel())
    lower_log_prob = log_probs.gather(-1, lower_ids.unsqueeze(-1)).squeeze(-1)
    upper_log_prob = log_probs.gather(-1, upper_ids.unsqueeze(-1)).squeeze(-1)
    return -(lower_weight * lower_log_prob + upper_weight * upper_log_prob)


def per_example_loss_for_modality(
    logits: torch.Tensor,
    targets: torch.Tensor,
    table: ModalityTable,
    raw_targets: torch.Tensor | None = None,
) -> torch.Tensor:
    loss_type = getattr(table.spec, "loss_type", "CE")
    loss_mix = getattr(table.spec, "loss_mix", None)
    if loss_mix is not None:
        if raw_targets is None:
            raise ValueError(f"{table.name}: raw targets are required for loss_mix")
        if table.spec.periodic_period is not None:
            raise ValueError(f"{table.name}: loss_mix does not support periodic targets")
        raw = raw_targets.to(dtype=torch.float32)
        transformed_raw = _loss_value_transform(raw, table)
        scale = torch.as_tensor(
            getattr(table, "continuous_loss_scale", 1.0),
            dtype=torch.float32,
            device=logits.device,
        ).clamp_min(torch.finfo(torch.float32).eps)
        mixed = torch.zeros_like(raw)
        ce_weight = float(loss_mix.get("CE", 0.0))
        if ce_weight:
            target_encoding = getattr(table.spec, "target_encoding", "one_hot")
            ce = (
                two_hot_cross_entropy(
                    logits,
                    raw_targets,
                    table.codec.bin_centers,
                    periodic_period=None,
                )
                if target_encoding == "two_hot"
                else F.cross_entropy(logits, targets, reduction="none")
            )
            mixed = mixed + ce_weight * ce.float()
        mae_weight = float(loss_mix.get("MAE", 0.0))
        if mae_weight:
            median = continuous_quantile_value(logits, table, 0.5)
            transformed_median = _loss_value_transform(median, table)
            mixed = mixed + mae_weight * (
                (transformed_median - transformed_raw) / scale
            ).abs()
        mse_weight = float(loss_mix.get("MSE", 0.0))
        if mse_weight:
            mean = continuous_loss_expected_value(logits.float(), table)
            mixed = mixed + mse_weight * (
                (mean - transformed_raw) / scale
            ).square()
        return mixed
    if loss_type == "CE":
        target_encoding = getattr(table.spec, "target_encoding", "one_hot")
        if target_encoding == "two_hot":
            if raw_targets is None:
                raise ValueError(
                    f"{table.name}: raw targets are required for two-hot CE loss"
                )
            return two_hot_cross_entropy(
                logits,
                raw_targets,
                table.codec.bin_centers,
                periodic_period=getattr(table.spec, "periodic_period", None),
            )
        return F.cross_entropy(logits, targets, reduction="none")
    if raw_targets is None:
        raise ValueError(f"{table.name}: raw targets are required for {loss_type} loss")
    pred_value = continuous_loss_expected_value(logits, table)
    raw = raw_targets.to(dtype=logits.dtype)
    if table.spec.periodic_period is not None:
        error = periodic_signed_error(pred_value, raw, table.spec.periodic_period)
    else:
        error = pred_value - _loss_value_transform(raw, table)
    scale = torch.as_tensor(
        getattr(table, "continuous_loss_scale", 1.0),
        dtype=logits.dtype,
        device=logits.device,
    ).clamp_min(torch.finfo(logits.dtype).eps)
    error = error / scale
    if loss_type == "MAE":
        return error.abs()
    if loss_type == "MSE":
        return error.square()
    raise ValueError(f"{table.name}: unsupported loss_type {loss_type!r}")


def loss_by_modality(
    logits_by_name: dict[str, torch.Tensor],
    targets: torch.Tensor,
    dataset: MultimodalDataset,
    unweighted_loss_sums: torch.Tensor | None = None,
    unweighted_counts: torch.Tensor | None = None,
    *,
    raw_targets: torch.Tensor | None = None,
    modality_groups: tuple[tuple[int, int, int], ...] | None = None,
    per_example_losses_out: list[torch.Tensor] | None = None,
    adaptive_loss_multipliers: torch.Tensor | None = None,
) -> torch.Tensor:
    def per_example_modality_loss(
        modality_id: int,
        logits: torch.Tensor,
        local_target: torch.Tensor,
        raw: torch.Tensor | None,
    ) -> torch.Tensor:
        table = dataset.tables[modality_id]
        return per_example_loss_for_modality(logits, local_target, table, raw)

    if len(dataset.query_modality_ids) == 1:
        modality_id = dataset.query_modality_ids[0]
        name = dataset.modality_names[modality_id]
        weight = float(dataset.tables[modality_id].spec.loss_weight)
        if adaptive_loss_multipliers is not None:
            weight = weight * adaptive_loss_multipliers[modality_id]
        per_example_loss = per_example_modality_loss(
            modality_id, logits_by_name[name], targets, raw_targets
        )
        if per_example_losses_out is not None:
            per_example_losses_out.append(per_example_loss.detach())
        if unweighted_loss_sums is not None and unweighted_counts is not None:
            with torch.no_grad():
                count = torch.as_tensor(
                    targets.numel(), device=targets.device, dtype=torch.float64
                )
                unweighted_loss_sums[modality_id] += (
                    per_example_loss.detach().double().sum()
                )
                unweighted_counts[modality_id] += count
        return weight * per_example_loss.mean()

    if modality_groups is None:
        raise ValueError("modality_groups are required for multi-modality loss")

    weighted_loss_sums = []
    unweighted_group_sums = []
    modality_ids = []
    counts = []
    allowed_modality_ids = set(dataset.query_modality_ids)
    expected_start = 0
    for modality_id, start, end in modality_groups:
        if modality_id not in allowed_modality_ids:
            raise ValueError(f"batch contains disabled modality {modality_id}")
        if start != expected_start or not start < end <= targets.numel():
            raise ValueError("modality group bounds are invalid")
        expected_start = end
        name = dataset.modality_names[modality_id]
        weight = float(dataset.tables[modality_id].spec.loss_weight)
        if adaptive_loss_multipliers is not None:
            weight = weight * adaptive_loss_multipliers[modality_id]
        raw = None if raw_targets is None else raw_targets[start:end]
        per_example_loss = per_example_modality_loss(
            modality_id,
            logits_by_name[name][start:end],
            targets[start:end],
            raw,
        )
        if per_example_losses_out is not None:
            per_example_losses_out.append(per_example_loss.detach())
        weighted_loss_sums.append(weight * per_example_loss.sum())
        if unweighted_loss_sums is not None and unweighted_counts is not None:
            unweighted_group_sums.append(per_example_loss.detach().double().sum())
            modality_ids.append(modality_id)
            counts.append(end - start)
    if not weighted_loss_sums:
        raise RuntimeError("batch contained no target modalities")
    if expected_start != targets.numel():
        raise ValueError("modality groups do not cover the complete batch")
    if unweighted_group_sums:
        with torch.no_grad():
            index = torch.as_tensor(
                modality_ids,
                device=unweighted_loss_sums.device,
                dtype=torch.long,
            )
            unweighted_loss_sums.index_add_(
                0,
                index,
                torch.stack(unweighted_group_sums),
            )
            unweighted_counts.index_add_(
                0,
                index,
                torch.as_tensor(
                    counts,
                    device=unweighted_counts.device,
                    dtype=unweighted_counts.dtype,
                ),
            )
    return torch.stack(weighted_loss_sums).sum() / targets.numel()


def periodic_mean(pmf: torch.Tensor, centers: torch.Tensor, period: float) -> torch.Tensor:
    angles = centers * (2.0 * torch.pi / float(period))
    sin_mean = pmf @ torch.sin(angles)
    cos_mean = pmf @ torch.cos(angles)
    mean = torch.atan2(sin_mean, cos_mean) * (float(period) / (2.0 * torch.pi))
    return torch.remainder(mean, float(period))


def periodic_signed_error(pred: torch.Tensor, target: torch.Tensor, period: float) -> torch.Tensor:
    half_period = float(period) / 2.0
    return torch.remainder(pred - target + half_period, float(period)) - half_period


def periodic_abs_error(pred: torch.Tensor, target: torch.Tensor, period: float) -> torch.Tensor:
    return periodic_signed_error(pred, target, period).abs()


def aggregate_loss(
    metrics: dict[str, float],
    modalities: list[str] | None = None,
    loss_weights: dict[str, float] | None = None,
) -> float:
    allowed = set(modalities) if modalities is not None else None
    suffix = "/objective_loss" if any(key.endswith("/objective_loss") for key in metrics) else "/loss"
    weighted_losses = [
        (
            value,
            1.0 if loss_weights is None else float(loss_weights.get(key.removesuffix(suffix), 0.0)),
        )
        for key, value in metrics.items()
        if key.endswith(suffix)
        and (allowed is None or key.removesuffix(suffix) in allowed)
        and metrics.get(f"{key.removesuffix(suffix)}/count", 1.0) > 0
        and (loss_weights is None or float(loss_weights.get(key.removesuffix(suffix), 0.0)) > 0)
    ]
    if not weighted_losses:
        raise ValueError("no positive-weight objective loss metrics to aggregate")
    total_weight = sum(weight for _loss, weight in weighted_losses)
    return float(sum(loss * weight for loss, weight in weighted_losses) / total_weight)


def positive_query_modalities(dataset: MultimodalDataset) -> list[str]:
    return [
        dataset.modality_names[modality_id]
        for modality_id in dataset.query_modality_ids
        if float(dataset.tables[modality_id].spec.query_weight) > 0.0
    ]


def checkpoint_selection_score(
    training: dict[str, Any], metrics: dict[str, float], objective_loss: float
) -> float:
    """Return a minimized validation score; default to the existing objective."""
    metric = training.get("checkpoint_metric")
    if metric is None:
        return objective_loss
    mode = training.get("checkpoint_metric_mode", "min")
    if mode not in ("min", "max"):
        raise ValueError("training.checkpoint_metric_mode must be min or max")
    value = float(metrics[metric])
    if not math.isfinite(value):
        raise ValueError(f"non-finite checkpoint metric {metric}: {value}")
    return -value if mode == "max" else value


def write_best_metrics(
    path: Path,
    *,
    primary_benchmark: str,
    primary_objective_loss: float,
    metrics_by_benchmark: dict[str, dict[str, float]],
    aggregate_objective_losses: dict[str, float],
    checkpoint_modality: str | None = None,
    checkpoint_modality_objective_loss: float | None = None,
) -> None:
    payload: dict[str, Any] = {
        "primary_benchmark": primary_benchmark,
        "primary_objective_loss": primary_objective_loss,
        "benchmarks": metrics_by_benchmark,
        "aggregate_objective_losses": aggregate_objective_losses,
    }
    if checkpoint_modality is not None:
        payload["checkpoint_modality"] = checkpoint_modality
    if checkpoint_modality_objective_loss is not None:
        payload["checkpoint_modality_objective_loss"] = checkpoint_modality_objective_loss
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def dataloader_worker_kwargs(num_workers: int) -> dict[str, bool]:
    return {"persistent_workers": True} if num_workers > 0 else {}


def sharded_eval_indices(size: int, rank: int, world_size: int) -> range:
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("evaluation rank must be within world_size")
    return range(rank, size, world_size)


EVALUATION_TOTAL_KEYS = (
    "objective_loss",
    "ce",
    "correct",
    "count",
    "absolute_error",
    "squared_error",
)


def reduce_evaluation_totals(
    totals: dict[str, dict[str, float]], device: torch.device
) -> None:
    names = list(totals)
    packed = torch.tensor(
        [[totals[name][key] for key in EVALUATION_TOTAL_KEYS] for name in names],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    for name, values in zip(names, packed.cpu().tolist(), strict=True):
        totals[name].update(dict(zip(EVALUATION_TOTAL_KEYS, values, strict=True)))


def resolve_config_path(path: str | Path, config_path: Path) -> Path:
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    if resolved.exists():
        return resolved
    config_relative = config_path.parent / resolved
    if config_relative.exists():
        return config_relative
    return resolved


def _merge_config(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_modality_edits(config: dict[str, Any]) -> dict[str, Any]:
    """Apply concise, name-based edits to an inherited modality list.

    Large multimodal configs otherwise have to repeat every modality merely to
    replace a data source, remove one target, or append a benchmark modality.
    The edits are resolved while loading YAML and are not visible to the model
    or dataset configuration after loading.
    """
    data_config = config.get("data")
    if not isinstance(data_config, dict) or "modality_edits" not in data_config:
        return config
    edits = data_config.pop("modality_edits")
    if not isinstance(edits, dict):
        raise ValueError("data.modality_edits must be a mapping")
    modalities = data_config.get("modalities")
    if not isinstance(modalities, list):
        raise ValueError("data.modality_edits requires data.modalities")

    remove = edits.get("remove", [])
    replace = edits.get("replace", [])
    append = edits.get("append", [])
    if not isinstance(remove, list) or not all(isinstance(name, str) for name in remove):
        raise ValueError("data.modality_edits.remove must be a list of names")
    if not isinstance(replace, list) or not all(isinstance(spec, dict) for spec in replace):
        raise ValueError("data.modality_edits.replace must be a list of modality mappings")
    if not isinstance(append, list) or not all(isinstance(spec, dict) for spec in append):
        raise ValueError("data.modality_edits.append must be a list of modality mappings")

    original_names = [str(spec.get("name")) for spec in modalities]
    if len(original_names) != len(set(original_names)):
        raise ValueError("inherited data.modalities contains duplicate names")
    unknown_remove = sorted(set(remove) - set(original_names))
    if unknown_remove:
        raise ValueError(f"cannot remove unknown modalities: {unknown_remove}")

    replacements: dict[str, dict[str, Any]] = {}
    for spec in replace:
        name = spec.get("name")
        if not isinstance(name, str):
            raise ValueError("every replacement modality requires a string name")
        if name not in original_names:
            raise ValueError(f"cannot replace unknown modality {name!r}")
        if name in replacements:
            raise ValueError(f"duplicate replacement modality {name!r}")
        replacements[name] = spec

    remove_names = set(remove)
    edited = [
        replacements.get(str(spec["name"]), spec)
        for spec in modalities
        if str(spec["name"]) not in remove_names
    ]
    existing_names = {str(spec["name"]) for spec in edited}
    for spec in append:
        name = spec.get("name")
        if not isinstance(name, str):
            raise ValueError("every appended modality requires a string name")
        if name in existing_names:
            raise ValueError(f"cannot append duplicate modality {name!r}")
        existing_names.add(name)
        edited.append(spec)
    data_config["modalities"] = edited
    return config


def load_config(config_path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Load YAML with an optional relative ``extends`` base configuration."""
    resolved = config_path.resolve()
    if resolved in _seen:
        chain = " -> ".join(str(path) for path in (*_seen, resolved))
        raise ValueError(f"cyclic config extends chain: {chain}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config must contain a mapping: {config_path}")
    base_name = config.pop("extends", None)
    if base_name is None:
        return _apply_modality_edits(config)
    if not isinstance(base_name, str):
        raise ValueError("config extends must be a path string")
    base_path = Path(base_name).expanduser()
    if not base_path.is_absolute():
        base_path = config_path.parent / base_path
    base = load_config(base_path, (*_seen, resolved))
    return _apply_modality_edits(_merge_config(base, config))


def default_log_dir_for_config(config_path: Path) -> Path:
    """Map a config path like configs/foo/bar.yaml to runs/foo/bar."""
    log_dir = config_path.expanduser().with_suffix("")
    if log_dir.is_absolute():
        try:
            log_dir = log_dir.relative_to(Path.cwd())
        except ValueError:
            parts = log_dir.parts
            for index, part in enumerate(parts):
                if part in {"config", "configs"}:
                    return Path("runs", *parts[index + 1 :])
            log_dir = Path(*log_dir.parts[1:])
    parts = log_dir.parts
    if parts and parts[0] in {"config", "configs"}:
        return Path("runs", *parts[1:])
    return Path("runs") / log_dir


def resolve_log_dir(config: dict[str, Any], config_path: Path) -> Path:
    configured = config.get("log_dir")
    if configured is not None:
        return Path(configured)
    return default_log_dir_for_config(config_path)


RESUME_CHECKPOINT_VERSION = 1
RESUME_CONFIG_IGNORED_TRAINING_KEYS = {
    "bad_batch_logging",
    "branch_checkpoint",
    "checkpoint_every",
    "diagnostics",
    "epochs",
    "find_unused_parameters",
    "log_every",
    "num_workers",
    "ddp_num_workers",
    "parallel_eval",
    "save_modality_checkpoints",
    "start_epoch",
}


def resume_compatibility_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return settings that must remain fixed when continuing a run."""
    compatible = copy.deepcopy(config)
    compatible.pop("log_dir", None)
    training = compatible.get("training")
    if isinstance(training, dict):
        for key in RESUME_CONFIG_IGNORED_TRAINING_KEYS:
            training.pop(key, None)
    return compatible


def validate_resume_config(
    checkpoint_config: dict[str, Any], current_config: dict[str, Any]
) -> None:
    if resume_compatibility_config(checkpoint_config) != resume_compatibility_config(
        current_config
    ):
        raise ValueError(
            "resume checkpoint configuration does not match the current model, "
            "data, optimizer, or training schedule settings"
        )


def validate_branch_config(
    checkpoint_config: dict[str, Any], current_config: dict[str, Any]
) -> None:
    """Validate a full-state branch with checkpoint-compatible interventions."""
    checkpoint_compatible = resume_compatibility_config(checkpoint_config)
    current_compatible = resume_compatibility_config(current_config)
    for compatible in (checkpoint_compatible, current_compatible):
        training = compatible.get("training")
        if isinstance(training, dict):
            training.pop("adaptive_query_sampling", None)
            training.pop("compile_mode", None)
        data = compatible.get("data")
        if isinstance(data, dict) and isinstance(data.get("modalities"), list):
            for modality in data["modalities"]:
                if isinstance(modality, dict):
                    # This runtime-only sampling policy changes no table,
                    # model, optimizer, or scheduler state and is therefore a
                    # supported full-state branch intervention.
                    modality.pop("adaptive_query_sampling", None)
                    # Loss mixtures are also runtime-only and parameter-shape
                    # neutral. A branch may change their weights while
                    # retaining model/optimizer/RNG state, which is useful
                    # when a diagnostic objective proves too noisy.
                    modality.pop("loss_mix", None)
        model = compatible.get("model")
        if isinstance(model, dict):
            # Geometry encodings have an identical external and parameter-shape
            # contract, so they can be compared while preserving optimizer,
            # scheduler, adaptive-sampling, and RNG state.
            model.pop("geometry_encoding", None)
    if checkpoint_compatible != current_compatible:
        raise ValueError(
            "branch checkpoint configuration does not match the current model, "
            "data, optimizer, or non-adaptive training schedule settings"
        )


def branch_loss_intervention_modalities(
    checkpoint_config: dict[str, Any], current_config: dict[str, Any]
) -> tuple[str, ...]:
    """Return modalities whose branch changes the optimized loss mixture."""

    def loss_mixes(config: dict[str, Any]) -> dict[str, dict[str, float] | None]:
        modalities = config.get("data", {}).get("modalities", [])
        if not isinstance(modalities, list):
            raise ValueError("data.modalities must be a list")
        result: dict[str, dict[str, float] | None] = {}
        for modality in modalities:
            if not isinstance(modality, dict) or not isinstance(
                modality.get("name"), str
            ):
                raise ValueError("every modality must be a named mapping")
            name = modality["name"]
            raw_mix = modality.get("loss_mix")
            if raw_mix is None:
                result[name] = None
            elif isinstance(raw_mix, dict):
                result[name] = {
                    str(component).upper(): float(weight)
                    for component, weight in raw_mix.items()
                }
            else:
                raise ValueError(f"{name}: loss_mix must be a mapping")
        return result

    checkpoint_mixes = loss_mixes(checkpoint_config)
    current_mixes = loss_mixes(current_config)
    if set(checkpoint_mixes) != set(current_mixes):
        raise ValueError("branch loss comparison requires identical modalities")
    return tuple(
        name
        for name in current_mixes
        if checkpoint_mixes[name] != current_mixes[name]
    )


def archive_run_directory(
    log_dir: Path, *, timestamp: str | None = None
) -> Path | None:
    if not log_dir.exists():
        return None
    timestamp = timestamp or time.strftime("%Y%m%d-%H%M%S")
    candidate = log_dir.with_name(f"{log_dir.name}.previous-{timestamp}")
    suffix = 1
    while candidate.exists():
        candidate = log_dir.with_name(
            f"{log_dir.name}.previous-{timestamp}-{suffix}"
        )
        suffix += 1
    log_dir.rename(candidate)
    return candidate


def select_resume_checkpoint(
    log_dir: Path,
    *,
    resume: str,
    new_run: bool,
) -> tuple[Path | None, Path | None]:
    """Resolve automatic continuation or archive an explicitly new run."""
    if new_run:
        return None, archive_run_directory(log_dir)
    if resume != "auto":
        checkpoint_path = Path(resume).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint_path}")
        return checkpoint_path, None

    checkpoint_path = log_dir / "last.pt"
    if checkpoint_path.is_file():
        return checkpoint_path, None
    if log_dir.exists() and any(log_dir.iterdir()):
        raise FileNotFoundError(
            f"run directory {log_dir} is nonempty but has no last.pt; "
            "use --new-run to archive it and start from scratch, or "
            "--resume PATH to select a continuation checkpoint"
        )
    return None, None


def capture_training_rng_state(device: torch.device) -> dict[str, Any]:
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state().tolist(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device).tolist()
    return state


def restore_training_rng_state(
    state: dict[str, Any], device: torch.device
) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["state"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if device.type == "cuda":
        if "cuda" not in state:
            raise ValueError("CUDA resume checkpoint is missing CUDA RNG state")
        torch.cuda.set_rng_state(
            torch.tensor(state["cuda"], dtype=torch.uint8), device
        )


def reset_cuda_peak_memory_stats(device: torch.device) -> None:
    """Start a new epoch-scoped CUDA peak-memory measurement."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_memory_metrics(device: torch.device) -> dict[str, float]:
    """Return current and epoch-peak PyTorch CUDA memory in GiB."""
    if device.type != "cuda":
        return {}
    gib = float(1024**3)
    return {
        "allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / gib,
    }


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_resume_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"resume checkpoint at {path} is not a mapping")
    if checkpoint.get("format_version") != RESUME_CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported resume checkpoint format at {path}: "
            f"{checkpoint.get('format_version')!r}"
        )
    required = {
        "model_state_dict",
        "optimizer_state_dict",
        "lr_schedule_state_dict",
        "next_epoch",
        "global_step",
        "best_loss",
        "best_modality_losses",
        "epochs_without_improvement",
        "rng_states",
        "train_generator_state",
        "world_size",
        "config",
        "stop_reason",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"resume checkpoint at {path} is missing fields: {missing}")
    return checkpoint


def adapt_checkpoint_state_dict_for_appended_modalities(
    model: torch.nn.Module,
    state_dict: dict[str, Any],
    *,
    checkpoint_config: dict[str, Any] | None,
    current_modality_names: Sequence[str] | None,
) -> dict[str, Any]:
    """Insert neutral ID columns for explicitly appended modalities.

    Modality IDs occupy the final columns of the processed feature block,
    immediately before the value-embedding block in ``token_embed.weight``.
    Existing feature and value columns remain byte-for-byte unchanged.
    """
    key = "token_embed.weight"
    if key not in state_dict:
        raise ValueError("checkpoint lacks token_embed.weight")
    old_weight = state_dict[key]
    new_weight = model.state_dict()[key]
    # Native checkpoints (including the lightweight ``best.pt`` state dict)
    # need no migration and may not carry the training config metadata.
    if old_weight.shape == new_weight.shape:
        return dict(state_dict)
    if checkpoint_config is None or current_modality_names is None:
        raise ValueError(
            "appended-modality checkpoint migration requires checkpoint config "
            "metadata and current modality names"
        )
    old_specs = checkpoint_config.get("data", {}).get("modalities")
    if not isinstance(old_specs, list):
        raise ValueError("checkpoint config lacks data.modalities")
    old_names = [item.get("name") for item in old_specs]
    current_names = list(current_modality_names)
    if current_names == old_names:
        return dict(state_dict)
    if current_names[: len(old_names)] != old_names or len(current_names) < len(old_names):
        raise ValueError(
            "appended-modality migration requires checkpoint modalities to be "
            "identical to or an unchanged ordered prefix of current modalities"
        )
    appended_count = len(current_names) - len(old_names)
    value_dim = getattr(model, "value_dim", None)
    if not isinstance(value_dim, int) or value_dim <= 0:
        raise ValueError("model does not expose a valid value_dim")
    old_feature_width = old_weight.shape[1] - value_dim
    new_feature_width = new_weight.shape[1] - value_dim
    if (
        old_weight.ndim != 2
        or new_weight.ndim != 2
        or old_weight.shape[0] != new_weight.shape[0]
        or new_feature_width - old_feature_width != appended_count
    ):
        raise ValueError(
            "token embedding shape is incompatible with a pure modality append: "
            f"checkpoint={tuple(old_weight.shape)} current={tuple(new_weight.shape)} "
            f"appended={appended_count}"
        )
    neutral_columns = old_weight.new_zeros(old_weight.shape[0], appended_count)
    migrated = dict(state_dict)
    migrated[key] = torch.cat(
        [
            old_weight[:, :old_feature_width],
            neutral_columns,
            old_weight[:, old_feature_width:],
        ],
        dim=1,
    )
    return migrated


def load_initial_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    *,
    device: torch.device,
    strict: bool,
    allow_appended_modalities: bool = False,
    current_modality_names: Sequence[str] | None = None,
    checkpoint_config: dict[str, Any] | None = None,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise TypeError(f"checkpoint at {checkpoint_path} does not contain a state dict")

    if all(isinstance(key, str) and key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    if allow_appended_modalities:
        embedded_config = (
            checkpoint.get("config") if isinstance(checkpoint, dict) else None
        )
        state_dict = adapt_checkpoint_state_dict_for_appended_modalities(
            model,
            state_dict,
            checkpoint_config=(
                checkpoint_config
                if checkpoint_config is not None
                else embedded_config
            ),
            current_modality_names=current_modality_names,
        )

    if not strict:
        model.load_state_dict(state_dict, strict=False)
        return

    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing: set[str] = set()
    if getattr(model, "static_text_projection", None) is not None:
        projection_keys = {
            key for key in model.state_dict() if key.startswith("static_text_projection.")
        }
        if getattr(model, "static_text_gate", None) is not None:
            projection_keys.add("static_text_gate")
        if not (projection_keys & set(state_dict)):
            allowed_missing.update(projection_keys)

        row_metadata_keys = {
            key for key in model.state_dict() if key.startswith("row_numeric_")
        }
        if not (row_metadata_keys & set(state_dict)):
            allowed_missing.update(row_metadata_keys)
    if getattr(model, "soft_context_gate", None) is not None:
        soft_gate_keys = {
            key for key in model.state_dict() if key.startswith("soft_context_gate.")
        }
        if not (soft_gate_keys & set(state_dict)):
            allowed_missing.update(soft_gate_keys)
    disallowed_missing = sorted(set(incompatible.missing_keys) - allowed_missing)
    unexpected = sorted(incompatible.unexpected_keys)
    if disallowed_missing or unexpected:
        raise RuntimeError(
            "checkpoint state mismatch: "
            f"missing={disallowed_missing}, unexpected={unexpected}"
        )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset: MultimodalDataset,
    device: torch.device,
    *,
    compute_ks: bool = True,
    distributed: bool = False,
    cudagraph_step_markers: bool = False,
) -> dict[str, float]:
    if distributed and not dist.is_initialized():
        raise RuntimeError("distributed evaluation requires an initialized process group")
    if distributed and compute_ks:
        raise ValueError("distributed evaluation requires eval.compute_ks: false")
    model.eval()
    totals = {
        name: {
            "objective_loss": 0.0,
            "ce": 0.0,
            "correct": 0.0,
            "count": 0.0,
            "absolute_error": 0.0,
            "squared_error": 0.0,
        }
        for name in dataset.modality_names
    }
    continuous_centers = {
        table.name: torch.as_tensor(table.codec.bin_centers, dtype=torch.float32, device=device)
        for table in dataset.tables
        if table.spec.target_kind == "continuous"
    }
    continuous_codecs = {
        table.name: table.codec
        for table in dataset.tables
        if table.spec.target_kind == "continuous"
    }
    periodic_periods = {
        table.name: table.spec.periodic_period
        for table in dataset.tables
        if table.spec.periodic_period is not None
    }
    pit_limits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = (
        {name: [] for name in continuous_codecs} if compute_ks else {}
    )
    output_names = tuple(
        dataset.modality_names[modality_id]
        for modality_id in dataset.query_modality_ids
    )

    for batch in loader:
        if cudagraph_step_markers:
            torch.compiler.cudagraph_mark_step_begin()
        (
            x_context,
            y_context,
            x_query,
            target,
            target_modality,
            _raw,
            context_valid,
            context_row_text_ids,
            query_row_text_ids,
            context_row_numeric,
            query_row_numeric,
        ) = unpack_model_batch(batch)
        apply_padding_mask = not bool(context_valid.all())
        x_context = x_context.to(device, non_blocking=True)
        y_context = y_context.to(device, non_blocking=True)
        x_query = x_query.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        target_modality = target_modality.to(device, non_blocking=True)
        raw = _raw.to(device, non_blocking=True)
        context_valid = context_valid.to(device, non_blocking=True)
        if context_row_text_ids is not None:
            context_row_text_ids = context_row_text_ids.to(device, non_blocking=True)
            query_row_text_ids = query_row_text_ids.to(device, non_blocking=True)
            context_row_numeric = context_row_numeric.to(device, non_blocking=True)
            query_row_numeric = query_row_numeric.to(device, non_blocking=True)
        logits_by_name = model(
            x_context,
            y_context,
            x_query,
            context_valid,
            output_names=output_names,
            apply_padding_mask=apply_padding_mask,
            context_row_text_ids=context_row_text_ids,
            query_row_text_ids=query_row_text_ids,
            context_row_numeric=context_row_numeric,
            query_row_numeric=query_row_numeric,
        )

        for modality_id in dataset.query_modality_ids:
            name = dataset.modality_names[modality_id]
            mask = target_modality == modality_id
            if not mask.any():
                continue
            logits = logits_by_name[name][mask]
            local_target = target[mask]
            table = dataset.tables[modality_id]
            objective_loss = per_example_loss_for_modality(logits, local_target, table, raw[mask]).sum()
            ce = F.cross_entropy(logits, local_target, reduction="sum")
            pred = logits.argmax(dim=-1)
            totals[name]["objective_loss"] += float(objective_loss.item())
            totals[name]["ce"] += float(ce.item())
            totals[name]["correct"] += float((pred == local_target).sum().item())
            totals[name]["count"] += float(mask.sum().item())
            if name in continuous_centers:
                pmf = logits.softmax(dim=-1)
                if name in periodic_periods:
                    pred_value = continuous_expected_value(logits, table)
                    signed_error = periodic_signed_error(pred_value, raw[mask], periodic_periods[name])
                else:
                    pred_value = continuous_expected_value(logits, table)
                    signed_error = pred_value - raw[mask]
                totals[name]["absolute_error"] += float(signed_error.abs().sum().item())
                totals[name]["squared_error"] += float(signed_error.square().sum().item())

                if compute_ks:
                    probs = pmf.detach().cpu().numpy().astype(np.float64, copy=False)
                    true_values = raw[mask].detach().cpu().numpy()
                    left, right = cdf_limits(probs, true_values, continuous_codecs[name])
                    finite = np.isfinite(left) & np.isfinite(right)
                    if finite.any():
                        pit_limits[name].append((left[finite], right[finite]))

    if distributed:
        reduce_evaluation_totals(totals, device)

    metrics: dict[str, float] = {}
    for name, vals in totals.items():
        count = max(vals["count"], 1.0)
        metrics[f"{name}/objective_loss"] = vals["objective_loss"] / count
        metrics[f"{name}/ce"] = vals["ce"] / count
        metrics[f"{name}/accuracy"] = vals["correct"] / count
        metrics[f"{name}/count"] = vals["count"]
        if name in continuous_centers and vals["count"] > 0:
            metrics[f"{name}/mae"] = vals["absolute_error"] / vals["count"]
            metrics[f"{name}/rmse"] = float(np.sqrt(vals["squared_error"] / vals["count"]))
            if compute_ks and pit_limits[name]:
                lefts, rights = zip(*pit_limits[name])
                metrics[f"{name}/ks_statistic"] = nonrandomized_ks(
                    np.concatenate(lefts), np.concatenate(rights)
                )
    return metrics


def main() -> None:
    startup_begin = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--resume",
        default="auto",
        metavar="PATH",
        help="Resume PATH, or 'auto' (the default) to use <log_dir>/last.pt.",
    )
    run_mode.add_argument(
        "--new-run",
        action="store_true",
        help="Archive an existing run directory and start from scratch.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    with StartupTimer(f"load config path={config_path}", True):
        config = load_config(config_path)
    log_dir = resolve_log_dir(config, config_path)
    startup_rank = int(os.environ.get("RANK", "0"))
    if args.new_run and startup_rank != 0:
        # Rank zero archives before entering process-group initialization; the
        # initialization rendezvous keeps other ranks from racing into training.
        resume_path, archived_log_dir = None, None
    else:
        resume_path, archived_log_dir = select_resume_checkpoint(
            log_dir,
            resume=args.resume,
            new_run=args.new_run,
        )
    branch_resume = False
    branch_checkpoint = config.get("training", {}).get("branch_checkpoint")
    if (
        resume_path is None
        and not args.new_run
        and branch_checkpoint is not None
    ):
        if not isinstance(branch_checkpoint, str):
            raise ValueError("training.branch_checkpoint must be a path string")
        resume_path = resolve_config_path(branch_checkpoint, config_path)
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"branch checkpoint does not exist: {resume_path}"
            )
        branch_resume = True
    if startup_rank == 0:
        if archived_log_dir is not None:
            print(
                f"resume=new archived_run={archived_log_dir}",
                flush=True,
            )
        elif branch_resume:
            print(f"resume=branch checkpoint={resume_path}", flush=True)
        elif resume_path is None:
            print("resume=new", flush=True)

    split_seed, training_seed = resolve_seeds(config)
    torch.manual_seed(training_seed)
    np.random.seed(training_seed)

    train_cfg = config["training"]
    eval_cfg = config.get("eval", {})
    capture_bad_batches = bad_batch_logging_enabled(train_cfg)
    validate_query_start_epochs(config)
    save_modality_checkpoints = configured_bool(
        train_cfg, "save_modality_checkpoints", default=True
    )
    float32_matmul_precision = configure_float32_matmul_precision(train_cfg)
    with StartupTimer("ddp/device setup", True):
        is_ddp, rank, world_size, device = ddp_setup()
    is_main = rank == 0
    diagnostics = bool(train_cfg.get("diagnostics", True)) and is_main
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    spatial_service = launch_configured_node_local_service(
        config,
        config_path,
        local_rank=local_rank,
    )
    if spatial_service is not None:
        spatial_settings = normalize_spatial_index_config(config["data"])
        if local_rank == 0:
            spatial_service.wait_ready(
                spatial_settings["startup_timeout_seconds"]
            )
        if is_ddp:
            dist.barrier()
        service_status = spatial_service.wait_ready(30.0)
        if diagnostics:
            print(
                "[spatial-index] node-local service connected "
                f"indexes={service_status['indexes']} pid={service_status['pid']}",
                flush=True,
            )
    sharded_eval = is_ddp and bool(eval_cfg.get("shard_across_ranks", False))
    benchmark_parallel_eval = (
        is_ddp and bool(train_cfg.get("parallel_eval", False)) and not sharded_eval
    )
    parallel_eval = sharded_eval or benchmark_parallel_eval
    compute_eval_ks = bool(eval_cfg.get("compute_ks", True))
    if sharded_eval and compute_eval_ks:
        raise ValueError("eval.shard_across_ranks requires eval.compute_ks: false")
    with StartupTimer("resolve batch sizes", diagnostics):
        train_batch_size, eval_batch_size = resolve_batch_sizes(train_cfg, world_size)

    with StartupTimer("build train dataset", diagnostics):
        train_ds = build_train_dataset(
            config,
            diagnostics=diagnostics,
            config_path=config_path,
            return_training_provenance=capture_bad_batches,
        )
    with StartupTimer("build eval datasets", diagnostics):
        eval_datasets = (
            build_eval_datasets(
                config,
                preloaded_tables=train_ds.tables,
                row_metadata_resources=train_ds.row_metadata_resources,
                diagnostics=diagnostics,
            )
            if is_main or parallel_eval
            else {}
        )
    train_generator = torch.Generator().manual_seed(training_seed)
    with StartupTimer("build train sampler", diagnostics):
        distributed_train_sampler = (
            DistributedSampler(
                train_ds,
                shuffle=True,
                seed=training_seed,
                # Padding repeats synthetic indices across ranks. The opt-in
                # non-repeating row stream instead drops at most world_size - 1
                # synthetic draws before the DataLoader's usual batch tail.
                drop_last=(
                    train_ds.query_row_sampling
                    == "shuffled_without_replacement"
                ),
            )
            if is_ddp
            else None
        )
        if train_ds.query_row_sampling == "shuffled_without_replacement":
            base_train_sampler = (
                distributed_train_sampler
                if distributed_train_sampler is not None
                else RandomSampler(train_ds, generator=train_generator)
            )
            train_sampler = PositionedSampler(
                base_train_sampler,
                rank=rank,
                world_size=world_size,
            )
        else:
            train_sampler = distributed_train_sampler

    num_workers = int(
        train_cfg.get("ddp_num_workers", train_cfg.get("num_workers", 4))
        if is_ddp
        else train_cfg.get("num_workers", 4)
    )
    with StartupTimer(f"create train DataLoader num_workers={num_workers}", diagnostics):
        train_loader = DataLoader(
            train_ds,
            batch_size=train_batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            generator=train_generator,
            collate_fn=modality_grouped_collate,
            **dataloader_worker_kwargs(num_workers),
        )
    eval_loaders: dict[str, DataLoader] = {}
    with StartupTimer("create eval DataLoaders", diagnostics):
        if eval_datasets:
            if sharded_eval:
                assigned_eval_names = set(eval_datasets)
            else:
                assigned_eval_names = {
                    name
                    for benchmark_id, name in enumerate(eval_datasets)
                    if not benchmark_parallel_eval or benchmark_id % world_size == rank
                }
            for name, dataset in eval_datasets.items():
                if name not in assigned_eval_names:
                    continue
                loader_dataset = (
                    Subset(
                        dataset,
                        sharded_eval_indices(len(dataset), rank, world_size),
                    )
                    if sharded_eval
                    else dataset
                )
                eval_loaders[name] = DataLoader(
                    loader_dataset,
                    batch_size=eval_batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=torch.cuda.is_available(),
                    generator=torch.Generator().manual_seed(split_seed),
                    **dataloader_worker_kwargs(num_workers),
                )

    model_cfg = config["model"]
    static_text_kwargs, static_text_settings = configured_static_text_model_kwargs(
        model_cfg,
        train_ds.modality_names,
        config_path=str(config_path),
        row_metadata_resources=train_ds.row_metadata_resources,
    )
    decoder_kwargs, decoder_settings = configured_continuous_decoder_kwargs(
        model_cfg, train_ds.tables, config_path=str(config_path)
    )
    model_value_dim = train_ds.max_classes
    if decoder_kwargs["categorical_context_encoder"] == "candidate_text":
        model_value_dim = max(
            (
                table.codec.num_classes
                for table in train_ds.tables
                if table.spec.target_kind == "continuous"
            ),
            default=1,
        )
    with StartupTimer("build model and move to device", diagnostics):
        model = MultimodalTransformer(
            n_features=train_ds.n_features,
            value_dim=model_value_dim,
            head_sizes=train_ds.head_sizes,
            d_model=model_cfg.get("d_model", 128),
            n_heads=model_cfg.get("n_heads", 4),
            n_layers=model_cfg.get("n_layers", 4),
            pe_scales=model_cfg.get("pe_scales", 16),
            input_normalization=model_cfg.get("input_normalization", "none"),
            geometry_encoding=model_cfg.get("geometry_encoding", "planar_lat_lon"),
            absolute_query_latitude_scope=model_cfg.get(
                "absolute_query_latitude_scope", "none"
            ),
            instance_centering=model_cfg.get("instance_centering", True),
            instance_rotation=model_cfg.get("instance_rotation", True),
            dropout=float(model_cfg.get("dropout", 0.1)),
            encoder_initialization=model_cfg.get("encoder_initialization"),
            **static_text_kwargs,
            **decoder_kwargs,
        ).to(device)

    # DataLoader workers need only the compact sampling subset. The model now owns
    # its GPU copies of the large embedding buffers, so do not keep duplicate CPU
    # embeddings/descriptions alive in every rank and inherited worker.
    if train_ds.row_metadata_resources is not None:
        sampling_row_metadata_resources = {
            key: train_ds.row_metadata_resources[key]
            for key in ("fallback_ids", "numeric_field_ids", "query_mode")
        }
        train_ds.row_metadata_resources = sampling_row_metadata_resources
        for dataset in eval_datasets.values():
            dataset.row_metadata_resources = sampling_row_metadata_resources
    del static_text_kwargs, decoder_kwargs

    from training_parameter_selection import select_trainable_parameters
    parameter_selection = select_trainable_parameters(
        model, train_cfg.get("trainable_parameter_prefixes")
    )
    if parameter_selection is not None and is_main:
        print(f"parameter_selection={parameter_selection}", flush=True)

    compile_model = bool(train_cfg.get("compile", False))
    with StartupTimer("compile model if enabled", diagnostics):
        if compile_model:
            model.compile(mode=train_cfg.get("compile_mode", "default"))

    init_checkpoint = train_cfg.get("init_checkpoint")
    with StartupTimer("load initial checkpoint if configured", diagnostics):
        if init_checkpoint and resume_path is None:
            init_checkpoint_path = resolve_config_path(init_checkpoint, config_path)
            init_checkpoint_config = train_cfg.get("init_checkpoint_config")
            checkpoint_config = None
            if init_checkpoint_config:
                init_checkpoint_config_path = resolve_config_path(
                    init_checkpoint_config, config_path
                )
                checkpoint_config = load_config(init_checkpoint_config_path)
            load_initial_checkpoint(
                model,
                init_checkpoint_path,
                device=device,
                strict=bool(train_cfg.get("init_checkpoint_strict", True)),
                allow_appended_modalities=bool(
                    train_cfg.get("init_checkpoint_allow_appended_modalities", False)
                ),
                current_modality_names=train_ds.modality_names,
                checkpoint_config=checkpoint_config,
            )
            if is_main:
                print(f"loaded_initial_checkpoint={init_checkpoint_path}", flush=True)
                if init_checkpoint_config:
                    print(
                        "loaded_initial_checkpoint_config="
                        f"{init_checkpoint_config_path}",
                        flush=True,
                    )

    query_modalities = config.get("data", {}).get("query_modalities")
    has_delayed_task_specific_queries = any(
        table.spec.query_weight > 0.0
        and table.spec.query_start_epoch > 0
        and modality_uses_task_specific_head(table, model_cfg)
        for table in train_ds.tables
        if query_modalities is None or table.name in query_modalities
    )
    auto_find_unused = (
        query_modalities is not None
        and len(query_modalities) < len(train_ds.modality_names)
    ) or has_delayed_task_specific_queries
    find_unused_parameters = bool(train_cfg.get("find_unused_parameters", auto_find_unused))
    if has_delayed_task_specific_queries and not find_unused_parameters:
        raise ValueError(
            "delayed modalities with task-specific heads require "
            "training.find_unused_parameters: true (or omit the setting to use "
            "the automatic value)"
        )
    with StartupTimer("wrap DDP if needed", diagnostics):
        if is_ddp:
            model = DistributedDataParallel(
                model,
                device_ids=[device.index],
                find_unused_parameters=find_unused_parameters,
                # Registered buffers are immutable lookup tables/constants that are
                # constructed identically on every rank. Re-broadcasting them before
                # every forward is both unnecessary and particularly expensive for
                # the large row-text embedding table.
                broadcast_buffers=False,
            )

    with StartupTimer("create optimizer", diagnostics):
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-6)),
        )

    precision = train_cfg.get("precision", "float32")
    precision_dtypes = {"float32": None, "bfloat16": torch.bfloat16}
    if precision not in precision_dtypes:
        raise ValueError("training.precision must be float32 or bfloat16")
    autocast_dtype = precision_dtypes[precision]

    total_epochs = int(train_cfg["epochs"])
    resume_checkpoint: dict[str, Any] | None = None
    branch_loss_reset_modalities: tuple[str, ...] = ()
    if resume_path is not None:
        with StartupTimer(
            f"load resume checkpoint path={resume_path}", diagnostics
        ):
            resume_checkpoint = load_resume_checkpoint(resume_path)
        if branch_resume:
            validate_branch_config(resume_checkpoint["config"], config)
            branch_loss_reset_modalities = branch_loss_intervention_modalities(
                resume_checkpoint["config"], config
            )
        else:
            validate_resume_config(resume_checkpoint["config"], config)
        checkpoint_world_size = int(resume_checkpoint["world_size"])
        if checkpoint_world_size != world_size:
            raise ValueError(
                "resume requires the same distributed world size: "
                f"checkpoint={checkpoint_world_size}, current={world_size}"
            )
        start_epoch = int(resume_checkpoint["next_epoch"])
        initial_global_step = int(resume_checkpoint["global_step"])
    else:
        start_epoch = int(train_cfg.get("start_epoch", 0))
        initial_global_step = start_epoch * len(train_loader)

    if start_epoch < 0:
        raise ValueError("training start epoch must be non-negative")
    if resume_checkpoint is None and start_epoch >= total_epochs:
        raise ValueError(
            "training.start_epoch must be less than training.epochs"
        )
    lr_schedule = LearningRateSchedule(
        optimizer,
        train_cfg.get("lr_schedule"),
        initial_global_step=initial_global_step,
    )

    if resume_checkpoint is not None:
        resume_model = (
            model.module if isinstance(model, DistributedDataParallel) else model
        )
        resume_model.load_state_dict(
            resume_checkpoint["model_state_dict"],
            strict=True,
        )
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        lr_schedule.load_state_dict(
            resume_checkpoint["lr_schedule_state_dict"]
        )
        stop_reason = resume_checkpoint["stop_reason"]
        if stop_reason == "early_stopping":
            if is_main:
                print(
                    f"resume=complete checkpoint={resume_path} "
                    "stop_reason=early_stopping",
                    flush=True,
                )
            if is_ddp:
                dist.destroy_process_group()
            return
        if start_epoch >= total_epochs:
            if is_main:
                print(
                    f"resume=complete checkpoint={resume_path} "
                    f"next_epoch={start_epoch} training_epochs={total_epochs}",
                    flush=True,
                )
            if is_ddp:
                dist.destroy_process_group()
            return
        if is_main:
            if branch_resume:
                resume_mode = "branch"
            else:
                resume_mode = "auto" if args.resume == "auto" else "explicit"
            print(
                f"resume={resume_mode} checkpoint={resume_path} "
                f"next_epoch={start_epoch} global_step={initial_global_step}",
                flush=True,
            )

    config["log_dir"] = str(log_dir)
    with StartupTimer(f"create SummaryWriter log_dir={log_dir}", diagnostics):
        writer = SummaryWriter(log_dir) if is_main else None
    if is_main:
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "config.yaml", "w") as f:
            yaml.safe_dump(config, f)
        print(f"device={device} ddp={is_ddp}")
        print(f"split_seed={split_seed} training_seed={training_seed}")
        print(f"modalities={train_ds.modality_names}")
        print(f"eval_benchmarks={list(eval_datasets)}")
        print(f"features={train_ds.n_features} value_dim={train_ds.max_classes} heads={train_ds.head_sizes}")
        print(f"depth_normalization_clip={train_ds.depth_normalization_clip}")
        print(f"query_row_sampling={train_ds.query_row_sampling}")
        print(
            f"modality_representation={static_text_settings['representation']} "
            + (
                f"encoder={static_text_settings['encoder_alias']} "
                + (
                    f"gate_init={static_text_settings['gate_init']} "
                    if static_text_settings["representation"] == "id_plus_text"
                    else ""
                )
                + f"projection={static_text_settings['projection']} "
                + f"cache={static_text_settings['cache_path']}"
                if static_text_settings["representation"] != "id"
                else "static_text=disabled"
            )
        )
        print(
            "soft_context_gating="
            f"{static_text_settings['soft_context_gating']}"
        )
        print(
            f"geometry_encoding={model_cfg.get('geometry_encoding', 'planar_lat_lon')} "
            "absolute_query_latitude_scope="
            f"{model_cfg.get('absolute_query_latitude_scope', 'none')}"
        )
        print(
            f"precision={precision} "
            f"float32_matmul_precision={float32_matmul_precision} "
            f"compile={compile_model}"
        )
        print(
            f"continuous_decoder={decoder_settings['type']} "
            f"shared_modalities={list(decoder_settings['shared_modalities'])}"
        )
        print(
            f"periodic_decoder={decoder_settings['periodic_type']} "
            "shared_modalities="
            f"{list(decoder_settings['shared_periodic_modalities'])}"
        )
        print(
            "separate_periodic_value_embedding="
            f"{decoder_settings['separate_periodic_value_embedding']} "
            "periodic_modalities="
            f"{list(decoder_settings['periodic_context_modalities'])}"
        )
        print(
            f"categorical_decoder={decoder_settings['categorical_type']} "
            "shared_modalities="
            f"{list(decoder_settings['shared_categorical_modalities'])}"
        )
        print(
            "categorical_context_encoder="
            f"{decoder_settings['categorical_context_encoder']}"
        )
        print(f"startup_seconds={time.perf_counter() - startup_begin:.3f}")
        print(
            f"train_batch_size_per_process={train_batch_size} "
            f"global_batch_size={train_batch_size * world_size} "
            f"eval_batch_size={eval_batch_size}"
        )
        if is_ddp:
            print(f"ddp_find_unused_parameters={find_unused_parameters}")
            print(
                f"ddp_num_workers={num_workers} parallel_eval={parallel_eval} "
                f"sharded_eval={sharded_eval} compute_eval_ks={compute_eval_ks}"
            )
        print(f"save_modality_checkpoints={save_modality_checkpoints}")
        print(f"checkpoint_every={train_cfg.get('checkpoint_every', 0)}")
        configured_modality_context = [
            (
                f"{table.name}(target_modality_drop_prob="
                f"{getattr(table.spec, 'target_modality_drop_prob', None)},"
                "validation_context_policy="
                f"{getattr(table.spec, 'validation_context_policy', None)})"
            )
            for table in train_ds.tables
            if getattr(table.spec, "target_modality_drop_prob", None)
            is not None
            or getattr(table.spec, "validation_context_policy", None)
            is not None
        ]
        print(
            "modality_context_settings="
            f"{configured_modality_context}"
        )
        print(
            "adaptive_query_sampling="
            f"{train_cfg.get('adaptive_query_sampling', False)} "
            "fixed_modalities="
            f"{[table.name for table in train_ds.tables if not table.spec.adaptive_query_sampling]}"
        )
        if branch_loss_reset_modalities:
            print(
                "branch_loss_tracking_reset_modalities="
                f"{list(branch_loss_reset_modalities)}",
                flush=True,
            )
        print(f"bad_batch_logging={capture_bad_batches}")
        print(
            f"start_epoch={start_epoch} "
            f"initial_global_step={initial_global_step}"
        )
        if "encoder_initialization" in model_cfg:
            print(
                f"encoder_initialization={model_cfg['encoder_initialization']}"
            )
        if lr_schedule.enabled:
            print(
                f"lr_schedule={train_cfg['lr_schedule']} "
                f"initial_learning_rates={lr_schedule.current_lrs()}"
            )
        if capture_bad_batches:
            modality_catalog = []
            for modality_id, table in enumerate(train_ds.tables):
                entry: dict[str, Any] = {
                    "id": modality_id,
                    "name": table.name,
                    "target_kind": table.spec.target_kind,
                    "target_column": table.spec.target_col,
                }
                if table.spec.target_kind == "categorical":
                    entry["categories"] = [
                        str(category) for category in table.codec.categories
                    ]
                modality_catalog.append(entry)
            write_bad_batch_catalog(
                log_dir / "bad_batches",
                modality_catalog,
            )

    global_step = initial_global_step
    log_every = int(train_cfg.get("log_every", 100))
    if log_every <= 0:
        raise ValueError("training.log_every must be positive")
    checkpoint_every = int(train_cfg.get("checkpoint_every", 0))
    if checkpoint_every < 0:
        raise ValueError("training.checkpoint_every must be non-negative")
    bad_batch_window = (
        BadBatchWindow(
            training_seed=training_seed,
            output_root=log_dir / "bad_batches",
            log_every=log_every,
        )
        if capture_bad_batches
        else None
    )
    max_grad_norm = float(train_cfg.get("max_grad_norm", 10.0))
    gradient_norm_window_max = torch.full(
        (), float("-inf"), device=device, dtype=torch.float64
    )
    diagnostic_parameter_groups = parameters_by_family(model) if is_main else {}
    family_gradient_norm_window_max: dict[str, torch.Tensor] = {}
    family_gradient_norms_at_total_max: dict[str, torch.Tensor] = {}
    best_loss = (
        float(resume_checkpoint["best_loss"])
        if resume_checkpoint is not None and not branch_loss_reset_modalities
        else float("inf")
    )
    best_selection_score = (
        float(resume_checkpoint.get("best_selection_score", best_loss))
        if resume_checkpoint is not None and not branch_loss_reset_modalities
        else float("inf")
    )
    best_modality_losses: dict[str, float] = (
        {
            str(name): float(loss)
            for name, loss in resume_checkpoint["best_modality_losses"].items()
            if name not in branch_loss_reset_modalities
        }
        if resume_checkpoint is not None
        else {}
    )
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 100))
    if early_stopping_patience <= 0:
        raise ValueError("training.early_stopping_patience must be positive")
    adaptive_query_sampling = AdaptiveQuerySampling(
        train_cfg.get("adaptive_query_sampling"),
        train_ds.modality_names,
        default_patience=early_stopping_patience,
        fixed_modalities=tuple(
            table.name
            for table in train_ds.tables
            if not table.spec.adaptive_query_sampling
        ),
    )
    if resume_checkpoint is not None:
        adaptive_state = resume_checkpoint.get(
            "adaptive_query_sampling_state_dict"
        )
        if adaptive_query_sampling.enabled and adaptive_state is None:
            raise ValueError(
                "adaptive query sampling resume checkpoint is missing its state"
            )
        if adaptive_state is not None:
            adaptive_query_sampling.load_state_dict(adaptive_state)
            adaptive_query_sampling.reset_modalities(
                branch_loss_reset_modalities
            )
        query_row_sampling_state = resume_checkpoint.get(
            "query_row_sampling_state_dict"
        )
        if (
            train_ds.query_row_sampling == "shuffled_without_replacement"
            and query_row_sampling_state is None
        ):
            raise ValueError(
                "shuffled query-row sampling resume checkpoint is missing its state"
            )
        if query_row_sampling_state is not None:
            train_ds.load_query_row_sampling_state_dict(
                query_row_sampling_state
            )
    train_ds.set_query_sampling_multipliers(
        adaptive_query_sampling.multiplier_array(train_ds.modality_names)
    )
    adaptive_loss_multipliers = (
        torch.as_tensor(
            adaptive_query_sampling.loss_multiplier_array(
                train_ds.modality_names
            ),
            device=device,
            dtype=torch.float32,
        )
        if adaptive_query_sampling.scales_training_loss
        else None
    )
    epochs_without_improvement = (
        int(resume_checkpoint["epochs_without_improvement"])
        if resume_checkpoint is not None and not branch_loss_reset_modalities
        else 0
    )
    if resume_checkpoint is not None:
        rng_states = resume_checkpoint["rng_states"]
        if len(rng_states) != world_size:
            raise ValueError(
                "resume checkpoint RNG state count does not match world size"
            )
        restore_training_rng_state(rng_states[rank], device)
        train_generator.set_state(resume_checkpoint["train_generator_state"])
        del resume_checkpoint
    previous_epoch_end = time.perf_counter()
    for epoch in range(start_epoch, total_epochs):
        epoch_start = time.perf_counter()
        reset_cuda_peak_memory_stats(device)
        should_stop = False
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        scheduled_samples = len(train_loader) * train_batch_size * world_size
        train_ds.set_epoch(epoch, scheduled_samples=scheduled_samples)
        active_query_modality_count = len(train_ds.active_query_modality_ids())
        model.train()
        output_names = tuple(
            train_ds.modality_names[modality_id]
            for modality_id in train_ds.query_modality_ids
        )
        train_loss_sums = torch.zeros(
            len(train_ds.modality_names), device=device, dtype=torch.float64
        )
        train_loss_counts = torch.zeros_like(train_loss_sums)
        train_gradient_norm_sum = torch.zeros((), device=device, dtype=torch.float64)
        train_clipped_batch_count = torch.zeros(
            (), device=device, dtype=torch.float64
        )

        batch_count = 0
        data_wait_seconds = 0.0
        compute_seconds = 0.0
        first_batch_wait_seconds: float | None = None
        wait_start = time.perf_counter()
        for batch in train_loader:
            (
                x_context,
                y_context,
                x_query,
                target,
                target_modality,
                _raw,
                context_valid,
                context_row_text_ids,
                query_row_text_ids,
                context_row_numeric,
                query_row_numeric,
                query_row,
                sample_index,
                worker_seed,
                query_raw_coordinates,
                context_source_rows,
                context_selection_modes,
            ) = unpack_training_batch(
                batch, expect_provenance=capture_bad_batches
            )
            if capture_bad_batches:
                assert query_row is not None
                assert sample_index is not None
                assert worker_seed is not None
                assert query_raw_coordinates is not None
                assert context_source_rows is not None
                assert context_selection_modes is not None
                bad_batch_model_inputs = {
                    "x_context": x_context,
                    "y_context": y_context,
                    "x_query": x_query,
                    "target": target,
                    "target_modality": target_modality,
                    "raw_target": _raw,
                    "context_valid": context_valid,
                    "context_row_text_ids": context_row_text_ids,
                    "query_row_text_ids": query_row_text_ids,
                    "context_row_numeric": context_row_numeric,
                    "query_row_numeric": query_row_numeric,
                }
                bad_batch_query_provenance = {
                    "query_row": query_row,
                    "sample_index": sample_index,
                    "worker_seed": worker_seed,
                    "target": target,
                    "target_modality": target_modality,
                    "raw_target": _raw,
                    "query_coordinates": x_query[:, :3],
                    "query_raw_coordinates": query_raw_coordinates,
                }
                bad_batch_context_provenance = {
                    "source_row": context_source_rows,
                    "selection_mode": context_selection_modes,
                }
            else:
                bad_batch_model_inputs = None
                bad_batch_query_provenance = None
                bad_batch_context_provenance = None
            batch_received = time.perf_counter()
            if compile_model:
                torch.compiler.cudagraph_mark_step_begin()
            modality_groups = contiguous_modality_groups(target_modality)
            batch_wait = batch_received - wait_start
            data_wait_seconds += batch_wait
            if first_batch_wait_seconds is None:
                first_batch_wait_seconds = batch_wait
                if is_main:
                    print(
                        f"epoch={epoch + 1} first_batch_wait_seconds={first_batch_wait_seconds:.3f}",
                        flush=True,
                    )
            apply_padding_mask = not bool(context_valid.all())
            x_context = x_context.to(device, non_blocking=True)
            y_context = y_context.to(device, non_blocking=True)
            x_query = x_query.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            raw = _raw.to(device, non_blocking=True)
            context_valid = context_valid.to(device, non_blocking=True)
            if context_row_text_ids is not None:
                context_row_text_ids = context_row_text_ids.to(device, non_blocking=True)
                query_row_text_ids = query_row_text_ids.to(device, non_blocking=True)
                context_row_numeric = context_row_numeric.to(device, non_blocking=True)
                query_row_numeric = query_row_numeric.to(device, non_blocking=True)
            log_this_step = (global_step + 1) % log_every == 0
            if is_main and log_this_step:
                max_abs_context_depth = x_context[..., 0].abs().max()
                max_abs_query_depth = x_query[..., 0].abs().max()
            else:
                max_abs_context_depth = None
                max_abs_query_depth = None

            optimizer.zero_grad(set_to_none=True)
            bad_batch_rng_state = (
                capture_rng_state(device) if capture_bad_batches else None
            )
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=autocast_dtype)
                if autocast_dtype is not None
                else nullcontext()
            )
            with autocast_context:
                logits_by_name = model(
                    x_context,
                    y_context,
                    x_query,
                    context_valid,
                    output_names=output_names,
                    apply_padding_mask=apply_padding_mask,
                    context_row_text_ids=context_row_text_ids,
                    query_row_text_ids=query_row_text_ids,
                    context_row_numeric=context_row_numeric,
                    query_row_numeric=query_row_numeric,
                )
                per_example_loss_parts: list[torch.Tensor] | None = (
                    [] if capture_bad_batches else None
                )
                loss = loss_by_modality(
                    logits_by_name,
                    target,
                    train_ds,
                    train_loss_sums,
                    train_loss_counts,
                    raw_targets=raw,
                    modality_groups=modality_groups,
                    per_example_losses_out=per_example_loss_parts,
                    adaptive_loss_multipliers=adaptive_loss_multipliers,
                )
            loss.backward()
            current_family_gradient_norms = (
                gradient_norms_by_family(diagnostic_parameter_groups)
                if is_main
                else {}
            )
            current_family_parameter_norms = (
                parameter_norms_by_family(diagnostic_parameter_groups)
                if is_main and log_this_step
                else {}
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm
            )
            gradient_norm_float64 = gradient_norm.detach().to(torch.float64)
            train_gradient_norm_sum.add_(gradient_norm_float64)
            train_clipped_batch_count.add_(gradient_norm_float64 > max_grad_norm)
            if is_main:
                gradient_norm_window_max = update_gradient_family_window(
                    current_family_gradient_norms,
                    gradient_norm_float64,
                    gradient_norm_window_max,
                    family_gradient_norm_window_max,
                    family_gradient_norms_at_total_max,
                )
            else:
                gradient_norm_window_max = torch.maximum(
                    gradient_norm_window_max, gradient_norm_float64
                )
            if capture_bad_batches:
                assert bad_batch_window is not None
                assert per_example_loss_parts is not None
                assert per_example_loss_parts
                assert query_row is not None
                assert sample_index is not None
                assert worker_seed is not None
                assert bad_batch_model_inputs is not None
                assert bad_batch_query_provenance is not None
                assert bad_batch_context_provenance is not None
                assert bad_batch_rng_state is not None
                bad_batch_window.add(
                    rank=rank,
                    world_size=world_size,
                    model=model,
                    optimizer=optimizer,
                    batch_step=global_step + 1,
                    epoch_index=epoch,
                    epoch_batch_index=batch_count,
                    gradient_norm=gradient_norm_float64,
                    objective_loss=loss,
                    per_example_loss=torch.cat(per_example_loss_parts),
                    model_inputs=bad_batch_model_inputs,
                    query_provenance=bad_batch_query_provenance,
                    context_provenance=bad_batch_context_provenance,
                    rng_state=bad_batch_rng_state,
                    output_names=output_names,
                    family_gradient_norms=current_family_gradient_norms,
                    precision=precision,
                )
            learning_rate_used = (
                lr_schedule.current_lrs()[0] if lr_schedule.enabled else None
            )
            optimizer.step()

            global_step += 1
            if lr_schedule.enabled:
                lr_schedule.set_lr_for_completed_steps(global_step)
            if log_this_step:
                if is_main:
                    assert writer is not None
                    writer.add_scalar("train/objective_loss", loss.item(), global_step)
                    writer.add_scalar("train/gradient_norm", gradient_norm, global_step)
                    if lr_schedule.enabled:
                        assert learning_rate_used is not None
                        writer.add_scalar(
                            "train/learning_rate",
                            learning_rate_used,
                            global_step,
                        )
                    writer.add_scalar(
                        "train/max_gradient_norm",
                        gradient_norm_window_max,
                        global_step,
                    )
                    assert max_abs_context_depth is not None
                    assert max_abs_query_depth is not None
                    family_names = list(current_family_gradient_norms)
                    diagnostics = [
                        (
                            "train/max_abs_normalized_context_depth",
                            max_abs_context_depth,
                        ),
                        (
                            "train/max_abs_normalized_query_depth",
                            max_abs_query_depth,
                        ),
                    ]
                    for family in family_names:
                        gradient_norm_for_family = current_family_gradient_norms[
                            family
                        ]
                        parameter_norm_for_family = current_family_parameter_norms[
                            family
                        ]
                        diagnostics.extend(
                            [
                                (
                                    f"train/gradient_norm_by_family/{family}",
                                    gradient_norm_for_family,
                                ),
                                (
                                    f"train/parameter_norm_by_family/{family}",
                                    parameter_norm_for_family,
                                ),
                                (
                                    f"train/relative_gradient_norm_by_family/{family}",
                                    gradient_norm_for_family
                                    / parameter_norm_for_family.clamp_min(1e-12),
                                ),
                                (
                                    f"train/max_gradient_norm_by_family/{family}",
                                    family_gradient_norm_window_max[family],
                                ),
                                (
                                    "train/gradient_norm_by_family_at_global_max/"
                                    f"{family}",
                                    family_gradient_norms_at_total_max[family],
                                ),
                            ]
                        )
                    diagnostic_values = torch.stack(
                        [tensor for _, tensor in diagnostics]
                    ).detach().cpu().tolist()
                    for (tag, _), value in zip(diagnostics, diagnostic_values):
                        writer.add_scalar(tag, value, global_step)
                if capture_bad_batches:
                    assert bad_batch_window is not None
                    bad_batch_window.write(
                        logging_step=global_step,
                        rank=rank,
                        world_size=world_size,
                        is_main=is_main,
                    )
                gradient_norm_window_max.fill_(float("-inf"))
                family_gradient_norm_window_max.clear()
                family_gradient_norms_at_total_max.clear()
            batch_count += 1
            batch_end = time.perf_counter()
            compute_seconds += batch_end - batch_received
            wait_start = batch_end

        train_end = time.perf_counter()
        mean_gradient_norm = float(
            (train_gradient_norm_sum / max(batch_count, 1)).item()
        )
        clipped_batch_fraction = float(
            (train_clipped_batch_count / max(batch_count, 1)).item()
        )
        if is_ddp:
            dist.all_reduce(train_loss_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_loss_counts, op=dist.ReduceOp.SUM)
            dist.barrier()
        eval_start = time.perf_counter()
        metrics_by_benchmark: dict[str, dict[str, float]] = {}
        if sharded_eval:
            eval_model = model.module
            metrics_by_benchmark = {
                name: evaluate(
                    eval_model,
                    loader,
                    eval_datasets[name],
                    device,
                    compute_ks=False,
                    distributed=True,
                    cudagraph_step_markers=compile_model,
                )
                for name, loader in eval_loaders.items()
            }
        elif benchmark_parallel_eval:
            eval_model = model.module
            local_metrics = {
                name: evaluate(
                    eval_model,
                    loader,
                    eval_datasets[name],
                    device,
                    compute_ks=compute_eval_ks,
                    cudagraph_step_markers=compile_model,
                )
                for name, loader in eval_loaders.items()
            }
            gathered_metrics: list[dict[str, dict[str, float]] | None] = [
                None
            ] * world_size
            dist.all_gather_object(gathered_metrics, local_metrics)
            for rank_metrics in gathered_metrics:
                if rank_metrics is not None:
                    metrics_by_benchmark.update(rank_metrics)
        if is_main:
            eval_model = model.module if isinstance(model, DistributedDataParallel) else model
            assert eval_datasets
            if not parallel_eval:
                assert eval_loaders
                metrics_by_benchmark = {
                    name: evaluate(
                        eval_model,
                        loader,
                        eval_datasets[name],
                        device,
                        compute_ks=compute_eval_ks,
                        cudagraph_step_markers=compile_model,
                    )
                    for name, loader in eval_loaders.items()
                }
            if set(metrics_by_benchmark) != set(eval_datasets):
                raise RuntimeError("evaluation did not produce every benchmark")
            objective_losses_by_benchmark = {
                name: aggregate_loss(
                    metrics,
                    [
                        eval_datasets[name].modality_names[modality_id]
                        for modality_id in eval_datasets[name].query_modality_ids
                    ],
                    {
                        table.name: float(table.spec.loss_weight)
                        for table in eval_datasets[name].tables
                    },
                )
                for name, metrics in metrics_by_benchmark.items()
            }
            primary_benchmark = config.get("eval", {}).get("primary_benchmark", "blocked_full_context")
            if primary_benchmark not in objective_losses_by_benchmark:
                primary_benchmark = next(iter(objective_losses_by_benchmark))
            val_objective_loss = objective_losses_by_benchmark[primary_benchmark]
            primary_metrics = metrics_by_benchmark[primary_benchmark]
            primary_dataset = eval_datasets[primary_benchmark]
            learning_rate_reduced = lr_schedule.step_validation(
                val_objective_loss,
                completed_steps=global_step,
            )
            adaptive_changes = adaptive_query_sampling.step(
                primary_metrics,
                positive_query_modalities(primary_dataset),
            )
            if adaptive_query_sampling.enabled:
                train_ds.set_query_sampling_multipliers(
                    adaptive_query_sampling.multiplier_array(
                        train_ds.modality_names
                    )
                )
                if adaptive_loss_multipliers is not None:
                    adaptive_loss_multipliers.copy_(
                        torch.as_tensor(
                            adaptive_query_sampling.loss_multiplier_array(
                                train_ds.modality_names
                            ),
                            device=device,
                            dtype=adaptive_loss_multipliers.dtype,
                        )
                    )
            assert writer is not None
            writer.add_scalar(
                "train/active_query_modalities",
                active_query_modality_count,
                epoch + 1,
            )
            writer.add_scalar(
                "train/mean_gradient_norm",
                mean_gradient_norm,
                epoch + 1,
            )
            writer.add_scalar(
                "train/clipped_batch_fraction",
                clipped_batch_fraction,
                epoch + 1,
            )
            if lr_schedule.enabled:
                writer.add_scalar(
                    "train/epoch_learning_rate",
                    lr_schedule.current_lrs()[0],
                    epoch + 1,
                )
            for benchmark, metrics in metrics_by_benchmark.items():
                writer.add_scalar(f"{benchmark}/objective_loss", objective_losses_by_benchmark[benchmark], epoch + 1)
                for key, value in metrics.items():
                    writer.add_scalar(f"{benchmark}/{key}", value, epoch + 1)
            if adaptive_query_sampling.enabled:
                for modality, multiplier in (
                    adaptive_query_sampling.multipliers.items()
                ):
                    writer.add_scalar(
                        f"adaptive_query_sampling/{modality}/multiplier",
                        multiplier,
                        epoch + 1,
                    )
                    writer.add_scalar(
                        (
                            "adaptive_query_sampling/"
                            f"{modality}/loss_multiplier"
                        ),
                        adaptive_query_sampling.loss_multipliers[modality],
                        epoch + 1,
                    )
                for (
                    modality,
                    old_multiplier,
                    new_multiplier,
                    old_loss_multiplier,
                    new_loss_multiplier,
                ) in adaptive_changes:
                    print(
                        "adaptive_query_sampling "
                        f"epoch={epoch + 1} modality={modality} "
                        "query_multiplier="
                        f"{old_multiplier:g}->{new_multiplier:g} "
                        "loss_multiplier="
                        f"{old_loss_multiplier:g}->{new_loss_multiplier:g}",
                        flush=True,
                    )
            gpu_memory = cuda_memory_metrics(device)
            for name, value in gpu_memory.items():
                writer.add_scalar(
                    f"system/gpu_memory_{name}",
                    value,
                    epoch + 1,
                )
            gpu_memory_summary = "".join(
                f"gpu_memory_{name}={value:.3f} "
                for name, value in gpu_memory.items()
            )
            for modality in positive_query_modalities(primary_dataset):
                modality_id = primary_dataset.modality_names.index(modality)
                train_count = float(train_loss_counts[modality_id].item())
                val_count = float(primary_metrics.get(f"{modality}/count", 0.0))
                if train_count <= 0.0 or val_count <= 0.0:
                    continue
                train_loss = float(
                    (train_loss_sums[modality_id] / train_loss_counts[modality_id]).item()
                )
                val_modality_loss = float(primary_metrics[f"{modality}/objective_loss"])
                writer.add_scalar(
                    f"overfit_gap/{modality}/objective_loss",
                    val_modality_loss - train_loss,
                    epoch + 1,
                )
            learning_rate_summary = (
                f"learning_rate={lr_schedule.current_lrs()[0]:.8g} "
                f"learning_rate_reduced={learning_rate_reduced} "
                if lr_schedule.enabled
                else ""
            )
            print(
                f"epoch={epoch + 1} primary={primary_benchmark} "
                f"objective_loss={val_objective_loss:.4f} objective_losses={objective_losses_by_benchmark} "
                f"train_seconds={train_end - epoch_start:.3f} "
                f"train_batches={batch_count} "
                f"mean_gradient_norm={mean_gradient_norm:.4f} "
                f"clipped_batch_fraction={clipped_batch_fraction:.4f} "
                f"{learning_rate_summary}"
                f"active_query_modalities={active_query_modality_count}/{len(train_ds.query_modality_ids)} "
                f"{gpu_memory_summary}"
                f"data_wait_seconds={data_wait_seconds:.3f} "
                f"compute_seconds={compute_seconds:.3f} "
                f"first_batch_wait_seconds={(first_batch_wait_seconds or 0.0):.3f} "
                f"eval_seconds={time.perf_counter() - eval_start:.3f} "
                f"epoch_seconds={time.perf_counter() - epoch_start:.3f} "
                f"validation_interval_seconds={time.perf_counter() - previous_epoch_end:.3f}"
            )
            previous_epoch_end = time.perf_counter()

            selection_score = checkpoint_selection_score(
                train_cfg, primary_metrics, val_objective_loss
            )
            if selection_score < best_selection_score:
                best_selection_score = selection_score
                best_loss = val_objective_loss
                epochs_without_improvement = 0
                torch.save(eval_model.state_dict(), log_dir / "best.pt")
                write_best_metrics(
                    log_dir / "best_metrics.json",
                    primary_benchmark=primary_benchmark,
                    primary_objective_loss=val_objective_loss,
                    metrics_by_benchmark=metrics_by_benchmark,
                    aggregate_objective_losses=objective_losses_by_benchmark,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= early_stopping_patience:
                    should_stop = True
                    print(
                        f"early_stopping epoch={epoch + 1} "
                        f"patience={early_stopping_patience} best_objective_loss={best_loss:.4f} "
                        f"checkpoint_metric={train_cfg.get('checkpoint_metric', 'objective_loss')} "
                        f"best_selection_score={best_selection_score:.6f}"
                    )
            if save_modality_checkpoints:
                for modality in positive_query_modalities(primary_dataset):
                    count = float(primary_metrics.get(f"{modality}/count", 0.0))
                    if count <= 0.0:
                        continue
                    modality_loss = float(primary_metrics[f"{modality}/objective_loss"])
                    if modality_loss < best_modality_losses.get(modality, float("inf")):
                        best_modality_losses[modality] = modality_loss
                        torch.save(eval_model.state_dict(), log_dir / f"best_{modality}.pt")
                        write_best_metrics(
                            log_dir / f"best_{modality}_metrics.json",
                            primary_benchmark=primary_benchmark,
                            primary_objective_loss=val_objective_loss,
                            metrics_by_benchmark=metrics_by_benchmark,
                            aggregate_objective_losses=objective_losses_by_benchmark,
                            checkpoint_modality=modality,
                            checkpoint_modality_objective_loss=modality_loss,
                        )
        if is_ddp and lr_schedule.enabled:
            learning_rates = torch.tensor(
                lr_schedule.current_lrs()
                if is_main
                else [0.0] * len(optimizer.param_groups),
                device=device,
                dtype=torch.float64,
            )
            dist.broadcast(learning_rates, src=0)
            lr_schedule.set_current_lrs(learning_rates.tolist())
        if is_ddp and adaptive_query_sampling.enabled:
            adaptive_multipliers = torch.tensor(
                (
                    np.stack(
                        (
                            adaptive_query_sampling.multiplier_array(
                                train_ds.modality_names
                            ),
                            adaptive_query_sampling.loss_multiplier_array(
                                train_ds.modality_names
                            ),
                        )
                    )
                    if is_main
                    else np.ones(
                        (2, len(train_ds.modality_names)),
                        dtype=np.float64,
                    )
                ),
                device=device,
                dtype=torch.float64,
            )
            dist.broadcast(adaptive_multipliers, src=0)
            train_ds.set_query_sampling_multipliers(
                adaptive_multipliers[0].cpu().numpy()
            )
            if adaptive_loss_multipliers is not None:
                adaptive_loss_multipliers.copy_(
                    adaptive_multipliers[1].to(
                        dtype=adaptive_loss_multipliers.dtype
                    )
                )
        if is_ddp:
            stop_tensor = torch.tensor(int(should_stop), device=device)
            dist.broadcast(stop_tensor, src=0)
            should_stop = bool(stop_tensor.item())
        local_rng_state = capture_training_rng_state(device)
        if is_ddp:
            gathered_rng_states: list[dict[str, Any] | None] = [
                None
            ] * world_size
            dist.all_gather_object(gathered_rng_states, local_rng_state)
            rng_states = [
                state for state in gathered_rng_states if state is not None
            ]
        else:
            rng_states = [local_rng_state]
        if is_main:
            stop_reason = (
                "early_stopping"
                if should_stop
                else "max_epochs"
                if epoch + 1 >= total_epochs
                else None
            )
            checkpoint_model = (
                model.module
                if isinstance(model, DistributedDataParallel)
                else model
            )
            checkpoint_payload = {
                "format_version": RESUME_CHECKPOINT_VERSION,
                "model_state_dict": checkpoint_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "lr_schedule_state_dict": lr_schedule.state_dict(),
                "next_epoch": epoch + 1,
                "global_step": global_step,
                "best_loss": best_loss,
                "best_selection_score": best_selection_score,
                "best_modality_losses": best_modality_losses,
                "adaptive_query_sampling_state_dict": (
                    adaptive_query_sampling.state_dict()
                ),
                "query_row_sampling_state_dict": (
                    train_ds.query_row_sampling_state_dict()
                ),
                "epochs_without_improvement": epochs_without_improvement,
                "rng_states": rng_states,
                "train_generator_state": train_generator.get_state(),
                "world_size": world_size,
                "config": config,
                "stop_reason": stop_reason,
            }
            atomic_torch_save(checkpoint_payload, log_dir / "last.pt")
            if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
                periodic_checkpoint = (
                    log_dir / f"checkpoint_epoch_{epoch + 1:04d}.pt"
                )
                atomic_torch_save(checkpoint_payload, periodic_checkpoint)
                print(
                    f"saved_periodic_checkpoint={periodic_checkpoint}",
                    flush=True,
                )
        if is_ddp:
            dist.barrier()
        if should_stop:
            break

    if writer is not None:
        writer.close()
    if spatial_service is not None:
        spatial_service.close()
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
