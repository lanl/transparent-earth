from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from badbatch.schema import BAD_BATCH_SCHEMA_VERSION, CONTEXT_SELECTION_MODES


CAPTURE_KINDS = ("maximum_gradient_batch", "random_comparison_batch")


def write_bad_batch_catalog(
    output_root: Path,
    modalities: list[dict[str, Any]],
) -> None:
    """Write the stable modality/category lookup used by inspection tools."""
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "catalog.json"
    payload = {
        "schema_version": BAD_BATCH_SCHEMA_VERSION,
        "context_selection_modes": CONTEXT_SELECTION_MODES,
        "modalities": modalities,
    }
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        # A v1 catalog has the same modality information and remains usable. A
        # new run should get v2, while an in-progress v17 run is not mutated.
        if existing.get("modalities") != modalities:
            raise ValueError(
                f"existing bad-batch catalog does not match this run: {path}"
            )
        return
    _atomic_json_dump(path, payload)


def bad_batch_logging_enabled(training_config: dict[str, Any]) -> bool:
    """Return whether exact interval bad-batch capture is enabled."""
    configured = training_config.get("bad_batch_logging", False)
    if isinstance(configured, bool):
        return configured
    if not isinstance(configured, dict):
        raise ValueError(
            "training.bad_batch_logging must be true, false, or a mapping"
        )
    enabled = configured.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("training.bad_batch_logging.enabled must be true or false")
    unknown = set(configured) - {"enabled"}
    if unknown:
        raise ValueError(
            "unknown training.bad_batch_logging options: "
            + ", ".join(sorted(unknown))
        )
    return enabled


def capture_rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    """Capture the RNG state immediately before a diagnostic forward pass."""
    state = {"cpu": torch.get_rng_state().cpu().clone()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device).cpu().clone()
    return state


def restore_rng_state(state: dict[str, torch.Tensor], device: torch.device) -> None:
    """Restore a state returned by :func:`capture_rng_state`."""
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        if "cuda" not in state:
            raise ValueError("capture does not contain a CUDA RNG state")
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def _unwrapped_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def _atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _cpu_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu().clone()


class BadBatchWindow:
    """Persist exactly one interval maximum and one uniform comparison.

    A replacement is written immediately after backward and before the optimizer
    update. Files within the active interval are overwritten atomically; no
    superseded running maxima are retained.
    """

    def __init__(
        self,
        *,
        training_seed: int,
        output_root: Path,
        log_every: int,
    ) -> None:
        if log_every <= 0:
            raise ValueError("log_every must be positive")
        self.training_seed = int(training_seed)
        self.output_root = Path(output_root)
        self.log_every = int(log_every)
        self._interval_logging_step: int | None = None
        self._interval_first_step: int | None = None
        self._interval_count = 0
        self._comparison_batch_offset: int | None = None
        self._maximum_gradient_norm = float("-inf")
        self._maximum_metadata: dict[str, Any] | None = None
        self._comparison_metadata: dict[str, Any] | None = None
        self._logging_step_gradient_norm = float("nan")
        self._family_gradient_norm_maxima: dict[str, float] = {}

    def _start_or_validate_interval(self, batch_step: int) -> int:
        logging_step = ((batch_step - 1) // self.log_every + 1) * self.log_every
        if self._interval_logging_step is None:
            self._interval_logging_step = logging_step
            self._interval_first_step = batch_step
            interval_root = self._interval_root
            if (interval_root / "manifest.json").exists():
                raise FileExistsError(
                    "refusing to overwrite completed bad-batch interval "
                    f"{interval_root}"
                )
            for kind in CAPTURE_KINDS:
                (interval_root / kind).mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(
                np.random.SeedSequence([self.training_seed, logging_step])
            )
            self._comparison_batch_offset = int(rng.integers(self.log_every))
        elif logging_step != self._interval_logging_step:
            raise RuntimeError(
                "bad-batch interval crossed a logging boundary without write(): "
                f"expected {self._interval_logging_step}, got {logging_step}"
            )
        return logging_step

    @property
    def _interval_root(self) -> Path:
        if self._interval_logging_step is None:
            raise RuntimeError("bad-batch interval has not started")
        return self.output_root / f"logging_step_{self._interval_logging_step:09d}"

    def _random_replaces(self, logging_step: int) -> bool:
        # Completed logging intervals always contain log_every batches, so their
        # uniformly sampled offset can be selected before the interval starts.
        # Every rank therefore writes the comparison exactly once.
        assert logging_step == self._interval_logging_step
        assert self._comparison_batch_offset is not None
        return self._interval_count - 1 == self._comparison_batch_offset

    def _write_capture(
        self,
        *,
        kind: str,
        rank: int,
        world_size: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        batch_step: int,
        epoch_index: int,
        epoch_batch_index: int,
        gradient_norm: float,
        objective_loss: torch.Tensor,
        per_example_loss: torch.Tensor,
        model_inputs: dict[str, torch.Tensor | None],
        query_provenance: dict[str, torch.Tensor],
        context_provenance: dict[str, torch.Tensor],
        rng_state: dict[str, torch.Tensor],
        output_names: tuple[str, ...],
        family_gradient_norms: dict[str, torch.Tensor],
        precision: str,
    ) -> dict[str, Any]:
        logging_step = self._interval_logging_step
        assert logging_step is not None
        capture_root = self._interval_root / kind
        payload: dict[str, Any] = {
            "schema_version": BAD_BATCH_SCHEMA_VERSION,
            "kind": kind,
            "tensorboard_logging_step": logging_step,
            "batch_step": int(batch_step),
            "epoch_index": int(epoch_index),
            "epoch": int(epoch_index) + 1,
            "epoch_batch_index": int(epoch_batch_index),
            "rank": int(rank),
            "world_size": int(world_size),
            "gradient_norm": float(gradient_norm),
            "objective_loss": float(objective_loss.detach().cpu()),
            "per_example_loss": _cpu_tensor(per_example_loss),
            "model_inputs": {
                name: None if value is None else _cpu_tensor(value)
                for name, value in model_inputs.items()
            },
            "query_provenance": {
                name: _cpu_tensor(value)
                for name, value in query_provenance.items()
            },
            "context_provenance": {
                name: _cpu_tensor(value)
                for name, value in context_provenance.items()
            },
            "rng_state": {
                name: _cpu_tensor(value) for name, value in rng_state.items()
            },
            "output_names": output_names,
            "family_gradient_norms": {
                name: float(value.detach().cpu())
                for name, value in family_gradient_norms.items()
            },
            "precision": precision,
            # Compatibility aliases consumed by badbatch.inspect.
            **{
                name: _cpu_tensor(query_provenance[name])
                for name in (
                    "query_row",
                    "sample_index",
                    "worker_seed",
                    "target",
                    "target_modality",
                    "raw_target",
                    "query_coordinates",
                    "query_raw_coordinates",
                )
            },
        }
        _atomic_torch_save(capture_root / f"rank_{rank}.pt", payload)
        if rank == 0:
            state = {
                "schema_version": BAD_BATCH_SCHEMA_VERSION,
                "capture_point": "after_backward_before_optimizer_step",
                "batch_step": int(batch_step),
                "model_state_dict": _unwrapped_model(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            _atomic_torch_save(capture_root / "state.pt", state)
        return {
            "batch_step": int(batch_step),
            "gradient_norm": float(gradient_norm),
            "objective_loss_rank_0": float(objective_loss.detach().cpu()),
            "family_gradient_norms": payload["family_gradient_norms"],
        }

    def add(
        self,
        *,
        rank: int,
        world_size: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        batch_step: int,
        epoch_index: int,
        epoch_batch_index: int,
        gradient_norm: torch.Tensor,
        objective_loss: torch.Tensor,
        per_example_loss: torch.Tensor,
        model_inputs: dict[str, torch.Tensor | None],
        query_provenance: dict[str, torch.Tensor],
        context_provenance: dict[str, torch.Tensor],
        rng_state: dict[str, torch.Tensor],
        output_names: tuple[str, ...],
        family_gradient_norms: dict[str, torch.Tensor],
        precision: str,
    ) -> None:
        logging_step = self._start_or_validate_interval(batch_step)
        self._interval_count += 1
        norm = float(gradient_norm.detach().cpu())
        self._logging_step_gradient_norm = norm
        for family, value in family_gradient_norms.items():
            family_norm = float(value.detach().cpu())
            self._family_gradient_norm_maxima[family] = max(
                family_norm,
                self._family_gradient_norm_maxima.get(family, float("-inf")),
            )

        common = dict(
            rank=rank,
            world_size=world_size,
            model=model,
            optimizer=optimizer,
            batch_step=batch_step,
            epoch_index=epoch_index,
            epoch_batch_index=epoch_batch_index,
            gradient_norm=norm,
            objective_loss=objective_loss,
            per_example_loss=per_example_loss,
            model_inputs=model_inputs,
            query_provenance=query_provenance,
            context_provenance=context_provenance,
            rng_state=rng_state,
            output_names=output_names,
            family_gradient_norms=family_gradient_norms,
            precision=precision,
        )
        if norm > self._maximum_gradient_norm:
            self._maximum_gradient_norm = norm
            self._maximum_metadata = self._write_capture(
                kind="maximum_gradient_batch", **common
            )
        if self._random_replaces(logging_step):
            self._comparison_metadata = self._write_capture(
                kind="random_comparison_batch", **common
            )

    def write(
        self,
        *,
        logging_step: int,
        rank: int,
        world_size: int,
        is_main: bool,
    ) -> None:
        if self._interval_logging_step != logging_step:
            raise RuntimeError(
                f"cannot finalize logging step {logging_step}; active interval is "
                f"{self._interval_logging_step}"
            )
        if self._maximum_metadata is None or self._comparison_metadata is None:
            raise RuntimeError("cannot finalize an empty bad-batch interval")
        if world_size > 1:
            dist.barrier()
        if is_main:
            manifest = {
                "schema_version": BAD_BATCH_SCHEMA_VERSION,
                "tensorboard_logging_step": int(logging_step),
                "interval_first_step": self._interval_first_step,
                "interval_last_step": int(logging_step),
                "interval_batch_count": self._interval_count,
                "world_size": int(world_size),
                "maximum_gradient_batch_step": self._maximum_metadata["batch_step"],
                "maximum_gradient_norm": self._maximum_metadata["gradient_norm"],
                "logging_step_gradient_norm": self._logging_step_gradient_norm,
                "random_comparison_batch_step": self._comparison_metadata["batch_step"],
                "random_comparison_gradient_norm": self._comparison_metadata["gradient_norm"],
                "family_gradient_norms_at_maximum": self._maximum_metadata[
                    "family_gradient_norms"
                ],
                "family_gradient_norm_maxima": self._family_gradient_norm_maxima,
            }
            _atomic_json_dump(self._interval_root / "manifest.json", manifest)
            _append_index_rows(
                self.output_root / "index.csv",
                manifest,
                maximum_objective_loss=self._maximum_metadata[
                    "objective_loss_rank_0"
                ],
                comparison_objective_loss=self._comparison_metadata[
                    "objective_loss_rank_0"
                ],
            )
        if world_size > 1:
            dist.barrier()
        self._reset()

    def _reset(self) -> None:
        self._interval_logging_step = None
        self._interval_first_step = None
        self._interval_count = 0
        self._comparison_batch_offset = None
        self._maximum_gradient_norm = float("-inf")
        self._maximum_metadata = None
        self._comparison_metadata = None
        self._logging_step_gradient_norm = float("nan")
        self._family_gradient_norm_maxima.clear()


def _atomic_json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _append_index_rows(
    path: Path,
    manifest: dict[str, Any],
    *,
    maximum_objective_loss: float,
    comparison_objective_loss: float,
) -> None:
    fieldnames = [
        "tensorboard_logging_step",
        "batch_kind",
        "batch_step",
        "gradient_norm",
        "objective_loss_rank_0",
    ]
    rows = [
        {
            "tensorboard_logging_step": manifest["tensorboard_logging_step"],
            "batch_kind": "maximum_gradient",
            "batch_step": manifest["maximum_gradient_batch_step"],
            "gradient_norm": manifest["maximum_gradient_norm"],
            "objective_loss_rank_0": maximum_objective_loss,
        },
        {
            "tensorboard_logging_step": manifest["tensorboard_logging_step"],
            "batch_kind": "random_comparison",
            "batch_step": manifest["random_comparison_batch_step"],
            "gradient_norm": manifest["random_comparison_gradient_norm"],
            "objective_loss_rank_0": comparison_objective_loss,
        },
    ]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
