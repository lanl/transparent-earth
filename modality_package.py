from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from data import ModalitySpec
from modality_catalog import validate_manifest


PACKAGE_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parent


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value.strip()


def _resolve_source(raw: str, package_path: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    root_candidate = (PROJECT_ROOT / path).resolve()
    package_candidate = (package_path.parent / path).resolve()
    if root_candidate.exists() or not package_candidate.exists():
        return root_candidate
    return package_candidate


@dataclass(frozen=True)
class ModalityPackage:
    path: Path
    modality_id: str
    modality_spec: dict[str, Any]
    manifest: dict[str, Any]
    row_metadata: dict[str, Any]

    @property
    def query_metadata_mode(self) -> str:
        return str(self.row_metadata["query"])


def load_modality_package(
    path: str | Path,
    *,
    validate_source: bool = False,
) -> ModalityPackage:
    package_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(package_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{package_path}: modality package must be a mapping")
    if raw.get("schema_version") != PACKAGE_SCHEMA_VERSION:
        raise ValueError(
            f"{package_path}: schema_version must be {PACKAGE_SCHEMA_VERSION}"
        )
    allowed = {
        "schema_version",
        "id",
        "data",
        "modality_text",
        "row_metadata",
        "category_text",
        "split",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{package_path}: unknown package keys: {unknown}")

    modality_id = _text(raw.get("id"), f"{package_path}.id")
    data = dict(_mapping(raw.get("data"), f"{package_path}.data"))
    data["name"] = modality_id
    source = _resolve_source(
        _text(data.get("path"), f"{package_path}.data.path"), package_path
    )
    data["path"] = str(source)

    split = _mapping(raw.get("split"), f"{package_path}.split")
    if split.get("kind") != "grouped":
        raise ValueError(f"{package_path}.split.kind must be 'grouped'")
    split_columns = split.get("columns")
    if not isinstance(split_columns, list) or not split_columns or not all(
        isinstance(column, str) and column for column in split_columns
    ):
        raise ValueError(f"{package_path}.split.columns must be a non-empty list")
    n_splits = split.get("n_splits")
    validation_fold = split.get("validation_fold")
    test_fold = split.get("test_fold")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 3:
        raise ValueError(f"{package_path}.split.n_splits must be an integer >= 3")
    if not all(
        isinstance(fold, int) and not isinstance(fold, bool) and 0 <= fold < n_splits
        for fold in (validation_fold, test_fold)
    ) or validation_fold == test_fold:
        raise ValueError(
            f"{package_path}.split validation/test folds must be distinct valid folds"
        )
    expected_train = sorted(set(range(n_splits)) - {validation_fold, test_fold})
    if split.get("train_folds") != expected_train:
        raise ValueError(
            f"{package_path}.split.train_folds must be the remaining folds "
            f"{expected_train}"
        )
    data["group_split"] = {
        "columns": list(split_columns),
        "n_splits": n_splits,
        "validation_fold": validation_fold,
        "test_fold": test_fold,
        "shuffle": bool(split.get("shuffle", True)),
        "seed": int(split.get("seed", 42)),
    }
    # Exercise the training data contract now, so package errors do not surface
    # after expensive text encoding.
    ModalitySpec(**data)

    text = _mapping(raw.get("modality_text"), f"{package_path}.modality_text")
    manifest = {
        "schema_version": 1,
        "id": modality_id,
        "display_name": text.get("display_name"),
        "property": text.get("property"),
        "measurement": text.get("measurement"),
        "dataset": text.get("dataset"),
        "training_mapping": {
            "target_col": data["target_col"],
            "target_kind": data["target_kind"],
        },
        "categories": None,
        "audit": text.get("audit"),
    }
    category_text = raw.get("category_text")
    if data["target_kind"] == "categorical":
        category_text = _mapping(
            category_text, f"{package_path}.category_text"
        )
        definitions = _mapping(
            category_text.get("definitions"),
            f"{package_path}.category_text.definitions",
        )
        manifest["categories"] = {
            "description": category_text.get("description"),
            "definitions": definitions,
            "definition_source": category_text.get("definition_source"),
        }
    elif category_text is not None:
        raise ValueError(
            f"{package_path}.category_text is only valid for categorical targets"
        )
    validate_manifest(manifest, source=str(package_path))
    quantity_kind = manifest["property"]["quantity_kind"]
    expected_target_kind = (
        "categorical" if quantity_kind == "categorical" else "continuous"
    )
    if data["target_kind"] != expected_target_kind:
        raise ValueError(
            f"{package_path}: modality text quantity_kind {quantity_kind!r} is "
            f"incompatible with data target_kind {data['target_kind']!r}"
        )
    if manifest["property"].get("periodic_period") != data.get("periodic_period"):
        raise ValueError(
            f"{package_path}: modality text and data periodic_period must match"
        )

    row = dict(_mapping(raw.get("row_metadata"), f"{package_path}.row_metadata"))
    if row.get("context") != "recorded":
        raise ValueError(f"{package_path}.row_metadata.context must be 'recorded'")
    if row.get("query") != "static_fallback":
        raise ValueError(
            f"{package_path}.row_metadata.query must be 'static_fallback'"
        )
    fields = row.get("fields")
    if not isinstance(fields, list):
        raise ValueError(f"{package_path}.row_metadata.fields must be a list")
    forbidden = {
        data.get("lat_col", "lat"),
        data.get("lon_col", "lon"),
        data.get("depth_col", "depth_m"),
        data["target_col"],
        *split_columns,
    }
    normalized_fields: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(fields):
        field_path = f"{package_path}.row_metadata.fields[{index}]"
        item = _mapping(item, field_path)
        column = _text(item.get("column"), f"{field_path}.column")
        if column in forbidden:
            raise ValueError(f"{field_path}: forbidden target/spatial/group column {column!r}")
        if column in seen:
            raise ValueError(f"{field_path}: duplicate column {column!r}")
        seen.add(column)
        field_type = str(item.get("type", "categorical"))
        if field_type not in {"categorical", "numeric"}:
            raise ValueError(f"{field_path}.type must be categorical or numeric")
        normalized_fields.append(
            {
                "column": column,
                "label": _text(item.get("label"), f"{field_path}.label"),
                "role": _text(item.get("role"), f"{field_path}.role"),
                "type": field_type,
            }
        )
    row["fields"] = normalized_fields

    package = ModalityPackage(
        path=package_path,
        modality_id=modality_id,
        modality_spec=data,
        manifest=manifest,
        row_metadata=row,
    )
    if validate_source:
        validate_modality_package_source(package)
    return package


def validate_modality_package_source(package: ModalityPackage) -> None:
    source = Path(package.modality_spec["path"])
    if not source.is_file():
        raise FileNotFoundError(f"{package.path}: missing Parquet source {source}")
    parquet = pq.ParquetFile(source)
    columns = set(parquet.schema.names)
    spec = package.modality_spec
    required = {
        spec["target_col"],
        spec.get("lat_col", "lat"),
        spec.get("lon_col", "lon"),
        spec.get("depth_col", "depth_m"),
        *spec["group_split"]["columns"],
        *(field["column"] for field in package.row_metadata["fields"]),
    }
    missing = sorted(required - columns)
    if missing:
        raise ValueError(f"{package.path}: source is missing columns {missing}")

    core_columns = [
        spec.get("lat_col", "lat"),
        spec.get("lon_col", "lon"),
        spec.get("depth_col", "depth_m"),
        spec["target_col"],
        *spec["group_split"]["columns"],
    ]
    frame = pd.read_parquet(source, columns=list(dict.fromkeys(core_columns)))
    for column in core_columns[:3]:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{package.path}: {column!r} contains non-finite values")
    if frame[spec["target_col"]].isna().any():
        raise ValueError(f"{package.path}: target contains missing values")
    group_count = len(
        pd.MultiIndex.from_frame(frame[spec["group_split"]["columns"]]).unique()
    )
    if group_count < spec["group_split"]["n_splits"]:
        raise ValueError(
            f"{package.path}: grouped split has {group_count} groups but requests "
            f"{spec['group_split']['n_splits']} folds"
        )

    if spec["target_kind"] == "categorical":
        observed = set(
            frame[spec["target_col"]].dropna().astype(str).unique()
        )
        defined = set(package.manifest["categories"]["definitions"])
        if observed != defined:
            raise ValueError(
                f"{package.modality_id}: category definitions mismatch: "
                f"missing={sorted(observed - defined)}, "
                f"extra={sorted(defined - observed)}"
            )
