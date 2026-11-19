#!/usr/bin/env python3
"""Prepare every derived data artifact required by a training config.

The repository's Parquet files are the source data.  This command performs the
remaining reproducible steps, in dependency order:

1. Resolve ``extends`` and ``modality_edits`` into the effective config.
2. Check every configured Parquet and the columns needed to read it.
3. Build frozen modality-description embeddings.
4. Build frozen categorical-candidate embeddings.
5. Build row-metadata embeddings (which depend on step 3).
6. Build the mmap-compatible modality table cache (which depends on step 5).
7. Reload and validate all configured artifacts, then write a build manifest.

Valid artifacts are skipped, so an interrupted run can be repeated safely.
Invalid or stale artifacts are rebuilt.  Source acquisition and scientific
preprocessing are deliberately outside this command: missing Parquets are
reported together before any expensive embedding or table-cache work begins.

Typical use from a fresh clone::

    uv run --extra modality-embeddings python scripts/prepare_training_data.py \
        --config configs/bigbase2/v14_from_scratch.yaml --device cuda

Use ``--offline`` on a compute node without network access after the configured
encoder has been placed in the Hugging Face cache.  Use ``--dry-run`` to perform
the complete preflight and show the planned commands without changing files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ModalitySpec
from modality_catalog import (
    load_catalog,
    load_category_embedding_cache,
    load_configured_row_metadata,
    load_embedding_cache,
    load_row_metadata_catalog,
    row_metadata_key,
    validate_category_embedding_cache,
    validate_config_coverage,
    validate_embedding_cache,
)
from scripts.build_category_embeddings import configured_category_labels
from scripts.build_modality_embeddings import ENCODERS
from scripts.build_row_metadata_embeddings import normalized_combinations
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config


@dataclass(frozen=True)
class Paths:
    config: Path
    static_catalog: Path | None
    static_cache: Path | None
    category_catalog: Path | None
    category_cache: Path | None
    row_catalog: Path | None
    row_cache: Path | None
    table_cache: Path
    manifest: Path


def _resolve_repo_path(raw: str | Path, config_path: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    # Runtime data paths in this repository are project-root-relative.  Retain
    # support for a config-relative path when it is the only existing choice.
    root_candidate = (ROOT / path).resolve()
    config_candidate = (config_path.parent / path).resolve()
    if root_candidate.exists() or not config_candidate.exists():
        return root_candidate
    return config_candidate


def _enabled_mapping(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not bool(raw.get("enabled", True)):
        return None
    return raw


def resolve_paths(config_path: Path, config: dict[str, Any]) -> Paths:
    model = config.get("model", {})
    static = _enabled_mapping(model.get("static_text"))
    static_cache = static_catalog = None
    if static is not None:
        if not isinstance(static.get("cache"), str):
            raise ValueError("model.static_text.cache must be configured")
        static_cache = _resolve_repo_path(static["cache"], config_path)
        static_catalog = _resolve_repo_path(
            static.get("catalog", "modality_catalog"), config_path
        )

    categories = _enabled_mapping(model.get("category_candidates"))
    category_cache = category_catalog = None
    if categories is not None:
        if not isinstance(categories.get("cache"), str):
            raise ValueError("model.category_candidates.cache must be configured")
        category_cache = _resolve_repo_path(categories["cache"], config_path)
        category_catalog = _resolve_repo_path(
            categories.get("catalog", "modality_catalog"), config_path
        )

    row = _enabled_mapping(static.get("row_metadata")) if static is not None else None
    row_cache = row_catalog = None
    if row is not None:
        if not isinstance(row.get("cache"), str):
            raise ValueError("model.static_text.row_metadata.cache must be configured")
        row_cache = _resolve_repo_path(row["cache"], config_path)
        row_catalog = _resolve_repo_path(
            row.get("catalog", "modality_catalog/row_metadata.yaml"), config_path
        )

    table_cache = configured_table_cache_path(config, config_path=config_path)
    if table_cache is None:
        raise ValueError("the config must define data.table_cache.path")
    table_cache = table_cache.resolve()
    manifest = table_cache.with_name(f"{table_cache.name}.prepare.json")
    return Paths(
        config=config_path,
        static_catalog=static_catalog,
        static_cache=static_cache,
        category_catalog=category_catalog,
        category_cache=category_cache,
        row_catalog=row_catalog,
        row_cache=row_cache,
        table_cache=table_cache,
        manifest=manifest,
    )


def configured_modality_packages(
    config: dict[str, Any], config_path: Path
) -> list[Path]:
    model = config.get("model", {})
    locations: list[str] = []
    static = model.get("static_text")
    if isinstance(static, dict):
        raw_locations = static.get("modality_packages", [])
        if not isinstance(raw_locations, list):
            raise ValueError("model.static_text.modality_packages must be a list")
        locations.extend(raw_locations)
        row = static.get("row_metadata")
        if isinstance(row, dict):
            raw_locations = row.get("modality_packages", [])
            if not isinstance(raw_locations, list):
                raise ValueError(
                    "model.static_text.row_metadata.modality_packages must be a list"
                )
            locations.extend(raw_locations)
    categories = model.get("category_candidates")
    if isinstance(categories, dict):
        raw_locations = categories.get("modality_packages", [])
        if not isinstance(raw_locations, list):
            raise ValueError(
                "model.category_candidates.modality_packages must be a list"
            )
        locations.extend(raw_locations)
    if not all(isinstance(path, str) and path for path in locations):
        raise ValueError("modality package paths must be non-empty strings")
    result: list[Path] = []
    seen: set[Path] = set()
    for location in locations:
        path = _resolve_repo_path(location, config_path)
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def preflight_sources(
    config: dict[str, Any],
    config_path: Path,
    *,
    additional_columns: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Validate all source files cheaply and return their identities."""
    errors: list[str] = []
    identities: dict[str, dict[str, Any]] = {}
    group_counts: dict[tuple[str, tuple[str, ...]], int] = {}
    for raw in config.get("data", {}).get("modalities", []):
        name = str(raw.get("name", "<unnamed>"))
        try:
            spec = ModalitySpec(**raw)
        except Exception as exc:
            errors.append(f"{name}: invalid modality settings: {exc}")
            continue
        path = _resolve_repo_path(spec.path, config_path)
        if not path.is_file():
            errors.append(f"{name}: missing Parquet: {path}")
            continue
        try:
            parquet = pq.ParquetFile(path)
            columns = set(parquet.schema.names)
            required = {spec.target_col, spec.lat_col, spec.lon_col, spec.depth_col}
            if spec.split_col is not None:
                required.add(spec.split_col)
            if additional_columns is not None:
                required.update(additional_columns.get(spec.name, set()))
            if spec.group_split is not None:
                required.update(spec.group_split["columns"])
            missing = sorted(required - columns)
            if missing:
                errors.append(f"{name}: {path} is missing columns {missing}")
            group_split = spec.group_split
            if (
                not missing
                and group_split is not None
                and (
                    group_split["validation_fold"] is not None
                    or group_split["test_fold"] is not None
                )
            ):
                group_columns = tuple(group_split["columns"])
                group_key = (str(path), group_columns)
                if group_key not in group_counts:
                    frame = pd.read_parquet(path, columns=list(group_columns))
                    group_counts[group_key] = len(
                        pd.MultiIndex.from_frame(frame).unique()
                    )
                n_groups = group_counts[group_key]
                if n_groups < int(group_split["n_splits"]):
                    errors.append(
                        f"{name}: group_split has {n_groups} groups but requests "
                        f"{group_split['n_splits']} folds"
                    )
            stat = path.stat()
            identities[str(path)] = {
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "rows": parquet.metadata.num_rows,
            }
        except Exception as exc:
            errors.append(f"{name}: cannot inspect {path}: {exc}")

    if not config.get("data", {}).get("modalities"):
        errors.append("resolved config has no data.modalities")
    if errors:
        rendered = "\n  - ".join(errors)
        raise ValueError(f"data preflight failed:\n  - {rendered}")
    return sorted(identities.values(), key=lambda item: item["path"])


def _metadata_path(cache: Path) -> Path:
    return cache.with_suffix(".json")


def _validate_static(
    paths: Paths,
    manifests: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    assert paths.static_cache is not None
    validate_embedding_cache(
        paths.static_cache,
        _metadata_path(paths.static_cache),
        manifests,
        require_exact=False,
    )
    cached_ids, _embeddings, _descriptions = load_embedding_cache(paths.static_cache)
    configured_ids = {
        str(spec["name"]) for spec in config.get("data", {}).get("modalities", [])
    }
    missing = sorted(configured_ids - set(cached_ids))
    if missing:
        raise ValueError(
            f"modality embedding cache lacks configured modalities: {missing}"
        )


def _validate_categories(
    paths: Paths, manifests: list[dict[str, Any]], config_path: Path
) -> None:
    if paths.category_cache is None:
        return
    assert paths.category_catalog is not None
    validate_category_embedding_cache(
        paths.category_cache,
        _metadata_path(paths.category_cache),
        manifests,
        paths.category_catalog,
        require_exact=False,
    )
    expected = configured_category_labels(config_path)
    modality_ids, labels, _embeddings, _descriptions = load_category_embedding_cache(
        paths.category_cache
    )
    cached: dict[str, set[str]] = {}
    for modality_id, label in zip(modality_ids, labels, strict=True):
        cached.setdefault(modality_id, set()).add(label)
    for name, labels_for_modality in expected.items():
        if cached.get(name, set()) != set(labels_for_modality):
            raise ValueError(f"category cache labels are stale for {name!r}")


def _validate_row_metadata(
    paths: Paths, config: dict[str, Any]
) -> dict[str, Any] | None:
    if paths.row_cache is None:
        return None
    resources = load_configured_row_metadata(
        config["model"], config["data"]["modalities"], config_path=paths.config
    )
    assert resources is not None
    assert paths.static_cache is not None
    static_ids, static_embeddings, _descriptions = load_embedding_cache(
        paths.static_cache
    )
    static_by_name = {name: index for index, name in enumerate(static_ids)}
    for position, spec in enumerate(config["data"]["modalities"]):
        static_position = static_by_name.get(spec["name"])
        if static_position is None or not np.allclose(
            resources["embeddings"][resources["fallback_ids"][position]],
            static_embeddings[static_position],
            atol=2e-5,
        ):
            raise ValueError(
                f"row-metadata fallback is stale for {spec['name']!r}"
            )
    catalog = resources["catalog"]
    missing: list[str] = []
    for spec in config["data"]["modalities"]:
        fields = catalog["modalities"][spec["name"]]
        combinations = normalized_combinations(
            _resolve_repo_path(spec["path"], paths.config),
            fields,
            catalog["missing_value"],
        )
        lookup = resources["lookup"][spec["name"]]
        for values in combinations:
            key = row_metadata_key(values)
            if key not in lookup:
                missing.append(f"{spec['name']}:{key}")
                if len(missing) == 10:
                    break
        if len(missing) == 10:
            break
    if missing:
        raise ValueError(f"row-metadata cache lacks configured values: {missing}")
    return resources


def _validate_table(
    paths: Paths, config: dict[str, Any], row_resources: dict[str, Any] | None
) -> None:
    load_table_cache(paths.table_cache, config, row_resources)


def _is_valid(label: str, validator: Callable[[], Any]) -> bool:
    try:
        validator()
    except Exception as exc:
        print(f"[stale] {label}: {exc}", flush=True)
        return False
    print(f"[skip]  {label}: valid", flush=True)
    return True


def _run(command: list[str], *, environment: dict[str, str], dry_run: bool) -> None:
    print(f"[run]   {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)


def _configured_encoder(config: dict[str, Any], requested: str | None) -> str:
    model = config.get("model", {})
    static = model.get("static_text")
    categories = model.get("category_candidates")
    static_encoder = static.get("encoder") if isinstance(static, dict) else None
    category_encoder = categories.get("encoder") if isinstance(categories, dict) else None
    configured = static_encoder or category_encoder
    if (
        static_encoder is not None
        and category_encoder is not None
        and static_encoder != category_encoder
    ):
        raise ValueError(
            "static-text and category-candidate builders currently require the same "
            f"encoder, got {static_encoder!r} and {category_encoder!r}"
        )
    encoder = requested or configured or "embeddinggemma-300m"
    if not isinstance(encoder, str):
        raise ValueError("pass --encoder or configure model.static_text.encoder")
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; choose one of {sorted(ENCODERS)}")
    if requested is not None and configured is not None and requested != configured:
        raise ValueError(
            f"--encoder {requested!r} conflicts with configured encoder {configured!r}"
        )
    return encoder


def _assert_builder_names(paths: Paths, encoder: str) -> None:
    expected_static = f"{encoder}.npz"
    if paths.static_cache is not None and paths.static_cache.name != expected_static:
        raise ValueError(
            f"model.static_text.cache must end in {expected_static!r}; got {paths.static_cache}"
        )
    if paths.category_cache is not None:
        expected = f"{encoder}-categories.npz"
        if paths.category_cache.name != expected:
            raise ValueError(
                f"model.category_candidates.cache must end in {expected!r}; "
                f"got {paths.category_cache}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and validate all derived artifacts needed for training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", required=True, help="training YAML (extends supported)")
    parser.add_argument("--encoder", choices=sorted(ENCODERS), help="defaults to config")
    parser.add_argument("--device", default="cpu", help="embedding device, e.g. cuda")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="forbid Hugging Face network access and use the local model cache",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even valid artifacts")
    parser.add_argument(
        "--dry-run", action="store_true", help="preflight and print commands without writing"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    invocation_dir = Path.cwd()
    supplied_config = Path(args.config).expanduser()
    config_path = (
        supplied_config if supplied_config.is_absolute() else invocation_dir / supplied_config
    ).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config does not exist: {config_path}")

    os.chdir(ROOT)
    config = load_config(config_path)
    paths = resolve_paths(config_path, config)
    package_paths = configured_modality_packages(config, config_path)
    encoder = _configured_encoder(config, args.encoder)
    _assert_builder_names(paths, encoder)
    print(f"[config] {config_path} ({len(config['data']['modalities'])} modalities)")
    static_manifests = (
        load_catalog(paths.static_catalog, modality_packages=package_paths)
        if paths.static_catalog is not None
        else []
    )
    category_manifests = (
        load_catalog(paths.category_catalog, modality_packages=package_paths)
        if paths.category_catalog is not None
        else []
    )
    for manifests in (static_manifests, category_manifests):
        if manifests:
            validate_config_coverage(manifests, config, validate_target_columns=False)
    row_columns: dict[str, set[str]] = {}
    if paths.row_catalog is not None:
        row_catalog = load_row_metadata_catalog(
            paths.row_catalog,
            config["data"]["modalities"],
            modality_packages=package_paths,
        )
        row_columns = {
            name: {field["column"] for field in fields}
            for name, fields in row_catalog["modalities"].items()
        }
    print("[preflight] checking Parquet files and schemas", flush=True)
    sources = preflight_sources(
        config, config_path, additional_columns=row_columns
    )
    print(f"[preflight] okay: {len(sources)} unique Parquets", flush=True)

    environment = os.environ.copy()
    if args.offline:
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"

    python = sys.executable
    commands: dict[str, list[str]] = {
        "modality": [
            python,
            "scripts/build_modality_embeddings.py",
            "--config",
            str(config_path),
            "--catalog",
            str(paths.static_catalog),
            "--encoder",
            encoder,
            "--output-dir",
            str(paths.static_cache.parent) if paths.static_cache else "",
            "--device",
            args.device,
        ],
        "categories": [
            python,
            "scripts/build_category_embeddings.py",
            "--config",
            str(config_path),
            "--catalog",
            str(paths.category_catalog),
            "--encoder",
            encoder,
            "--output-dir",
            str(paths.category_cache.parent) if paths.category_cache else "",
            "--device",
            args.device,
        ],
        "row-metadata": [
            python,
            "scripts/build_row_metadata_embeddings.py",
            "--config",
            str(config_path),
            "--catalog",
            str(paths.static_catalog),
            "--row-catalog",
            str(paths.row_catalog) if paths.row_catalog else "",
            "--encoder",
            encoder,
            "--static-cache",
            str(paths.static_cache) if paths.static_cache else "",
            "--output",
            str(paths.row_cache) if paths.row_cache else "",
            "--device",
            args.device,
        ],
        "table-cache": [
            python,
            "utils/build_raster_table_cache.py",
            "--config",
            str(config_path),
            "--force",
        ],
    }
    package_arguments = [
        argument
        for package_path in package_paths
        for argument in ("--modality-package", str(package_path))
    ]
    for stage in ("modality", "categories", "row-metadata"):
        commands[stage].extend(package_arguments)

    statuses: dict[str, str] = {}
    static_changed = False
    if paths.static_cache is None:
        statuses["modality"] = "disabled"
    else:
        static_valid = _is_valid(
            "modality embeddings",
            lambda: _validate_static(paths, static_manifests, config),
        )
        if args.force or not static_valid:
            static_changed = True
            _run(commands["modality"], environment=environment, dry_run=args.dry_run)
            statuses["modality"] = "planned" if args.dry_run else "built"
            if not args.dry_run:
                _validate_static(paths, static_manifests, config)
        else:
            statuses["modality"] = "skipped-valid"

    if paths.category_cache is None:
        statuses["categories"] = "disabled"
    else:
        categories_valid = _is_valid(
            "category embeddings",
            lambda: _validate_categories(paths, category_manifests, config_path),
        )
        if args.force or not categories_valid:
            _run(commands["categories"], environment=environment, dry_run=args.dry_run)
            statuses["categories"] = "planned" if args.dry_run else "built"
            if not args.dry_run:
                _validate_categories(paths, category_manifests, config_path)
        else:
            statuses["categories"] = "skipped-valid"

    row_resources: dict[str, Any] | None = None
    if paths.row_cache is None:
        statuses["row-metadata"] = "disabled"
    else:
        try:
            row_resources = _validate_row_metadata(paths, config)
        except Exception as exc:
            print(f"[stale] row-metadata embeddings: {exc}", flush=True)
            row_valid = False
        else:
            print("[skip]  row-metadata embeddings: valid", flush=True)
            row_valid = True
        if static_changed and row_valid:
            print(
                "[rebuild] row-metadata embeddings: modality embeddings changed",
                flush=True,
            )
        if args.force or static_changed or not row_valid:
            _run(commands["row-metadata"], environment=environment, dry_run=args.dry_run)
            statuses["row-metadata"] = "planned" if args.dry_run else "built"
            if not args.dry_run:
                row_resources = _validate_row_metadata(paths, config)
        else:
            statuses["row-metadata"] = "skipped-valid"

    table_valid = False
    if row_resources is not None or paths.row_cache is None:
        table_valid = _is_valid(
            "table cache", lambda: _validate_table(paths, config, row_resources)
        )
    else:
        print("[stale] table cache: row-metadata dependency will be rebuilt first")
    if args.force or not table_valid:
        _run(commands["table-cache"], environment=environment, dry_run=args.dry_run)
        statuses["table-cache"] = "planned" if args.dry_run else "built"
        if not args.dry_run:
            if row_resources is None and paths.row_cache is not None:
                row_resources = _validate_row_metadata(paths, config)
            _validate_table(paths, config, row_resources)
    else:
        statuses["table-cache"] = "skipped-valid"

    train_command = f"uv run python train.py --config {shlex.quote(str(config_path))}"
    sweep_command = (
        "uv run python utils/dan3_sweep.py --no-numactl "
        f"{shlex.quote(str(config_path))}"
    )
    if not args.dry_run:
        resolved_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": str(config_path),
            "resolved_config_sha256": hashlib.sha256(resolved_json.encode()).hexdigest(),
            "encoder": encoder,
            "encoder_model": ENCODERS[encoder]["model"],
            "encoder_revision": ENCODERS[encoder]["revision"],
            "modality_count": len(config["data"]["modalities"]),
            "sources": sources,
            "artifacts": {
                "static_text": str(paths.static_cache) if paths.static_cache else None,
                "categories": str(paths.category_cache) if paths.category_cache else None,
                "row_metadata": str(paths.row_cache) if paths.row_cache else None,
                "table_cache": str(paths.table_cache),
            },
            "stages": statuses,
            "training_commands": {"single_process": train_command, "dan3": sweep_command},
        }
        paths.manifest.parent.mkdir(parents=True, exist_ok=True)
        temporary = paths.manifest.with_name(f".{paths.manifest.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, paths.manifest)
        print(f"[done]  manifest: {paths.manifest}")
    else:
        print("[done]  dry run; no files were changed")
    print(f"[train] single process: {train_command}")
    print(f"[train] dan3 launcher:   {sweep_command}")


if __name__ == "__main__":
    main()
