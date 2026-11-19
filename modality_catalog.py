from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml


SCHEMA_VERSION = 1
ROW_METADATA_SCHEMA_VERSION = 1
CATEGORY_DEFINITIONS_SCHEMA_VERSION = 1
CATEGORY_EMBEDDING_SCHEMA_VERSION = 1
ROW_METADATA_FALLBACK_KEY = "__NO_ROW_METADATA__"
ROW_METADATA_KEY_SEPARATOR = "\x1f"
ROW_METADATA_MAX_VALUE_CHARS = 160
QUANTITY_KINDS = {"continuous", "categorical", "periodic"}
AUDIT_STATUSES = {"verified", "needs_review"}
STATIC_TEXT_PROJECTION_TYPES = {"linear", "mlp"}
STATIC_TEXT_PROJECTION_ACTIVATIONS = {"gelu", "relu", "silu"}
ROW_METADATA_QUERY_MODES = {"static_fallback", "recorded"}


def _require_text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value.strip()


def _require_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    return value


def normalize_row_metadata_value(value: Any, missing_value: str = "not provided") -> str:
    if (
        value is None
        or type(value).__name__ == "NAType"
        or (isinstance(value, (float, np.floating)) and np.isnan(value))
    ):
        return missing_value
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return missing_value
    if len(text) > ROW_METADATA_MAX_VALUE_CHARS:
        text = text[: ROW_METADATA_MAX_VALUE_CHARS - 1].rstrip() + "…"
    if ROW_METADATA_KEY_SEPARATOR in text:
        raise ValueError("row metadata contains the reserved key separator")
    return text


def row_metadata_key(values: list[str] | tuple[str, ...]) -> str:
    return ROW_METADATA_KEY_SEPARATOR.join(values)


def render_row_metadata_description(
    static_description: str,
    fields: list[dict[str, str]],
    values: list[str] | tuple[str, ...],
) -> str:
    if len(fields) != len(values):
        raise ValueError("row metadata field/value lengths differ")
    if not fields:
        return static_description
    details = " ".join(
        f"{field['label'].strip().capitalize()}: {value}."
        for field, value in zip(fields, values, strict=True)
    )
    return f"{static_description} Observation metadata. {details}"


def load_row_metadata_catalog(
    path: str | Path,
    modality_specs: list[dict[str, Any]],
    *,
    modality_packages: list[str | Path] | tuple[str | Path, ...] = (),
) -> dict[str, Any]:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or raw.get("schema_version") != ROW_METADATA_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: row metadata schema_version must be {ROW_METADATA_SCHEMA_VERSION}"
        )
    missing_value = _require_text(raw.get("missing_value"), f"{path}.missing_value")
    availability = _require_mapping(raw.get("availability"), f"{path}.availability")
    if availability.get("context") != "recorded":
        raise ValueError(f"{path}.availability.context must be 'recorded'")
    if availability.get("query") != "static_fallback":
        raise ValueError(f"{path}.availability.query must be 'static_fallback'")
    modalities = dict(_require_mapping(raw.get("modalities"), f"{path}.modalities"))
    for package_path in modality_packages:
        from modality_package import load_modality_package

        package = load_modality_package(package_path)
        modalities[package.modality_id] = {
            "fields": package.row_metadata["fields"]
        }
    expected = [spec["name"] for spec in modality_specs]
    missing = sorted(set(expected) - set(modalities))
    if missing:
        raise ValueError(f"{path}: row metadata modality mismatch: missing={missing}")
    normalized: dict[str, list[dict[str, str]]] = {}
    for spec in modality_specs:
        name = spec["name"]
        entry = _require_mapping(modalities[name], f"{path}.modalities.{name}")
        fields = entry.get("fields")
        if not isinstance(fields, list):
            raise ValueError(f"{path}.modalities.{name}.fields must be a list")
        forbidden = {
            spec.get("lat_col", "lat"),
            spec.get("lon_col", "lon"),
            spec.get("depth_col", "depth_m"),
            spec["target_col"],
        }
        seen: set[str] = set()
        normalized_fields = []
        for index, field in enumerate(fields):
            field_path = f"{path}.modalities.{name}.fields[{index}]"
            field = _require_mapping(field, field_path)
            column = _require_text(field.get("column"), f"{field_path}.column")
            label = _require_text(field.get("label"), f"{field_path}.label")
            role = _require_text(field.get("role"), f"{field_path}.role")
            field_type = str(field.get("type", "categorical"))
            if field_type not in {"categorical", "numeric"}:
                raise ValueError(
                    f"{field_path}.type must be 'categorical' or 'numeric'"
                )
            if column in forbidden:
                raise ValueError(f"{field_path}: forbidden spatial/target column {column!r}")
            if column in seen:
                raise ValueError(f"{field_path}: duplicate column {column!r}")
            seen.add(column)
            normalized_fields.append(
                {
                    "column": column,
                    "label": label,
                    "role": role,
                    "type": field_type,
                }
            )
        normalized[name] = normalized_fields
    return {
        "schema_version": ROW_METADATA_SCHEMA_VERSION,
        "missing_value": missing_value,
        "availability": dict(availability),
        "modalities": normalized,
    }


def validate_manifest(manifest: dict[str, Any], *, source: str = "manifest") -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{source}: schema_version must be {SCHEMA_VERSION}")
    _require_text(manifest.get("id"), f"{source}.id")
    _require_text(manifest.get("display_name"), f"{source}.display_name")

    prop = _require_mapping(manifest.get("property"), f"{source}.property")
    for key in ("name", "interpretation", "quantity_kind", "unit", "value_transform"):
        _require_text(prop.get(key), f"{source}.property.{key}")
    kind = prop["quantity_kind"]
    if kind not in QUANTITY_KINDS:
        raise ValueError(f"{source}.property.quantity_kind must be one of {sorted(QUANTITY_KINDS)}")
    period = prop.get("periodic_period")
    if kind == "periodic":
        if not isinstance(period, (int, float)) or period <= 0:
            raise ValueError(f"{source}.property.periodic_period must be positive")
    elif period is not None:
        raise ValueError(f"{source}.property.periodic_period is only valid for periodic quantities")

    measurement = _require_mapping(manifest.get("measurement"), f"{source}.measurement")
    for key in ("method", "spatial_support", "uncertainty"):
        _require_text(measurement.get(key), f"{source}.measurement.{key}")

    dataset = _require_mapping(manifest.get("dataset"), f"{source}.dataset")
    _require_text(dataset.get("provenance"), f"{source}.dataset.provenance")
    for key in ("preprocessing", "documentation"):
        values = dataset.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{source}.dataset.{key} must be a non-empty list")
        for index, value in enumerate(values):
            _require_text(value, f"{source}.dataset.{key}[{index}]")

    mapping = _require_mapping(manifest.get("training_mapping"), f"{source}.training_mapping")
    for key in ("target_col", "target_kind"):
        _require_text(mapping.get(key), f"{source}.training_mapping.{key}")
    if mapping["target_kind"] not in {"continuous", "categorical"}:
        raise ValueError(f"{source}.training_mapping.target_kind is invalid")

    categories = manifest.get("categories")
    if mapping["target_kind"] == "categorical":
        categories = _require_mapping(categories, f"{source}.categories")
        _require_text(categories.get("description"), f"{source}.categories.description")
        definitions = categories.get("definitions")
        definitions_file = categories.get("definitions_file")
        definition_source = categories.get("definition_source")
        if not definitions and not definitions_file and not definition_source:
            raise ValueError(
                f"{source}.categories needs definitions, definitions_file, or "
                "definition_source"
            )
        if definitions is not None:
            definitions = _require_mapping(definitions, f"{source}.categories.definitions")
            for key, value in definitions.items():
                _require_text(key, f"{source}.categories.definitions key")
                _require_text(value, f"{source}.categories.definitions[{key!r}]")
        if definitions_file is not None:
            _require_text(definitions_file, f"{source}.categories.definitions_file")
    elif categories is not None:
        raise ValueError(f"{source}.categories is only valid for categorical targets")

    audit = _require_mapping(manifest.get("audit"), f"{source}.audit")
    if audit.get("status") not in AUDIT_STATUSES:
        raise ValueError(f"{source}.audit.status must be one of {sorted(AUDIT_STATUSES)}")
    notes = audit.get("notes", [])
    if not isinstance(notes, list):
        raise ValueError(f"{source}.audit.notes must be a list")
    for index, note in enumerate(notes):
        _require_text(note, f"{source}.audit.notes[{index}]")


def load_catalog(
    catalog_dir: str | Path,
    *,
    modality_packages: list[str | Path] | tuple[str | Path, ...] = (),
) -> list[dict[str, Any]]:
    manifest_dir = Path(catalog_dir) / "manifests"
    paths = sorted(manifest_dir.glob("*.yaml"))
    if not paths:
        raise ValueError(f"no manifests found in {manifest_dir}")
    manifests = []
    seen: set[str] = set()
    for path in paths:
        manifest = yaml.safe_load(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError(f"{path}: manifest must be a mapping")
        validate_manifest(manifest, source=str(path))
        modality_id = manifest["id"]
        if modality_id in seen:
            raise ValueError(f"duplicate modality id {modality_id!r}")
        if path.stem != modality_id:
            raise ValueError(f"{path}: filename must match modality id {modality_id!r}")
        seen.add(modality_id)
        manifests.append(manifest)
    positions = {manifest["id"]: index for index, manifest in enumerate(manifests)}
    package_ids: set[str] = set()
    for package_path in modality_packages:
        from modality_package import load_modality_package

        package = load_modality_package(package_path)
        if package.modality_id in package_ids:
            raise ValueError(
                f"duplicate modality package id {package.modality_id!r}"
            )
        package_ids.add(package.modality_id)
        position = positions.get(package.modality_id)
        if position is None:
            positions[package.modality_id] = len(manifests)
            manifests.append(package.manifest)
        else:
            # A package is the self-contained, run-specific source of truth. It
            # may replace a repository catalog entry during migration to the new
            # format, while retaining that entry's deterministic position.
            manifests[position] = package.manifest
    return manifests


def render_description(manifest: dict[str, Any]) -> str:
    validate_manifest(manifest)
    prop = manifest["property"]
    measurement = manifest["measurement"]
    dataset = manifest["dataset"]
    parts = [
        f"Property: {manifest['display_name']}.",
        f"Interpretation: {prop['interpretation']}",
        f"Value semantics: {prop['quantity_kind']}; unit: {prop['unit']}; transformation: {prop['value_transform']}.",
    ]
    if prop["quantity_kind"] == "periodic":
        parts.append(f"Periodicity: {prop['periodic_period']:g} degrees.")
    parts.extend(
        [
            f"Measurement method: {measurement['method']}",
            f"Spatial support: {measurement['spatial_support']}",
            f"Uncertainty: {measurement['uncertainty']}",
            f"Provenance: {dataset['provenance']}",
            "Preprocessing: " + " ".join(dataset["preprocessing"]),
        ]
    )
    categories = manifest.get("categories")
    if categories:
        # Individual label definitions remain auditable in the manifest, but are
        # intentionally reserved for the later candidate-label decoder. Expanding
        # them here makes property identity depend on vocabulary size and can exceed
        # compact encoders' sequence limits.
        parts.append(f"Category semantics: {categories['description']}")
    return " ".join(part.strip() for part in parts)


def load_category_definitions(
    manifest: dict[str, Any], catalog_dir: str | Path
) -> dict[str, str]:
    """Load the complete label-to-meaning mapping for a categorical manifest."""
    validate_manifest(manifest)
    if manifest["training_mapping"]["target_kind"] != "categorical":
        raise ValueError(f"{manifest['id']}: category definitions require a categorical target")
    categories = manifest["categories"]
    inline = categories.get("definitions")
    definitions_file = categories.get("definitions_file")
    if inline is not None and definitions_file is not None:
        raise ValueError(
            f"{manifest['id']}: use either inline definitions or definitions_file, not both"
        )
    if inline is not None:
        definitions = dict(inline)
    elif definitions_file is not None:
        path = Path(catalog_dir) / str(definitions_file)
        raw = yaml.safe_load(path.read_text())
        if (
            not isinstance(raw, dict)
            or raw.get("schema_version") != CATEGORY_DEFINITIONS_SCHEMA_VERSION
        ):
            raise ValueError(
                f"{path}: schema_version must be {CATEGORY_DEFINITIONS_SCHEMA_VERSION}"
            )
        if raw.get("modality_id") != manifest["id"]:
            raise ValueError(f"{path}: modality_id must be {manifest['id']!r}")
        definitions = _require_mapping(raw.get("definitions"), f"{path}.definitions")
    else:
        raise ValueError(
            f"{manifest['id']}: definition_source is documentation only; candidate "
            "decoding requires definitions or definitions_file"
        )
    normalized: dict[str, str] = {}
    for label, meaning in definitions.items():
        normalized[_require_text(label, f"{manifest['id']} category label")] = _require_text(
            meaning, f"{manifest['id']} category {label!r}"
        )
    if not normalized:
        raise ValueError(f"{manifest['id']}: category definitions cannot be empty")
    return normalized


def render_category_description(
    manifest: dict[str, Any], label: str, meaning: str
) -> str:
    """Render compact property-aware text for one candidate category."""
    validate_manifest(manifest)
    prop = manifest["property"]
    return " ".join(
        [
            f"Property: {manifest['display_name']}.",
            f"Interpretation: {prop['interpretation']}",
            f"Category label: {label}.",
            f"Category meaning: {meaning}",
        ]
    )


def category_descriptions(
    manifests: list[dict[str, Any]], catalog_dir: str | Path
) -> list[tuple[str, str, str]]:
    """Return deterministic (modality, label, description) candidate rows."""
    rows: list[tuple[str, str, str]] = []
    for manifest in manifests:
        if manifest["training_mapping"]["target_kind"] != "categorical":
            continue
        definitions = load_category_definitions(manifest, catalog_dir)
        for label in sorted(definitions):
            rows.append(
                (
                    manifest["id"],
                    label,
                    render_category_description(manifest, label, definitions[label]),
                )
            )
    return rows


def description_sha256(description: str) -> str:
    return hashlib.sha256(description.encode("utf-8")).hexdigest()


def validate_config_coverage(
    manifests: list[dict[str, Any]],
    config_path: str | Path | dict[str, Any],
    *,
    require_exact: bool = False,
    validate_target_columns: bool = True,
) -> None:
    config = (
        config_path
        if isinstance(config_path, dict)
        else yaml.safe_load(Path(config_path).read_text())
    )
    specs = config["data"]["modalities"]
    by_id = {manifest["id"]: manifest for manifest in manifests}
    configured = [spec["name"] for spec in specs]
    missing = sorted(set(configured) - set(by_id))
    extra = sorted(set(by_id) - set(configured))
    if missing or (require_exact and extra):
        raise ValueError(f"catalog/config mismatch: missing={missing}, extra={extra}")
    for spec in specs:
        mapping = by_id[spec["name"]]["training_mapping"]
        keys = (
            ("target_col", "target_kind")
            if validate_target_columns
            else ("target_kind",)
        )
        for key in keys:
            if mapping[key] != spec[key]:
                raise ValueError(
                    f"{spec['name']}: manifest {key}={mapping[key]!r} does not match config {spec[key]!r}"
                )
        period = by_id[spec["name"]]["property"].get("periodic_period")
        if period != spec.get("periodic_period"):
            raise ValueError(f"{spec['name']}: periodic_period does not match config")


def load_embedding_cache(path: str | Path) -> tuple[list[str], np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as cache:
        ids = cache["ids"].astype(str).tolist()
        embeddings = cache["embeddings"].astype(np.float32, copy=False)
        descriptions = cache["descriptions"].astype(str).tolist()
    if embeddings.ndim != 2 or embeddings.shape[0] != len(ids):
        raise ValueError("invalid embedding cache shape")
    if len(descriptions) != len(ids) or not np.isfinite(embeddings).all():
        raise ValueError("invalid embedding cache contents")
    return ids, embeddings, descriptions


def validate_embedding_cache(
    cache_path: str | Path,
    metadata_path: str | Path,
    manifests: list[dict[str, Any]],
    *,
    require_exact: bool = True,
) -> None:
    ids, embeddings, descriptions = load_embedding_cache(cache_path)
    manifest_by_id = {manifest["id"]: manifest for manifest in manifests}
    unknown = sorted(set(ids) - set(manifest_by_id))
    if unknown:
        raise ValueError(f"embedding cache contains unknown modality ids: {unknown}")
    expected_ids = [manifest["id"] for manifest in manifests]
    expected_descriptions = [
        render_description(manifest_by_id[modality_id]) for modality_id in ids
    ]
    expected_hashes = [description_sha256(description) for description in expected_descriptions]
    if require_exact and ids != expected_ids:
        raise ValueError("embedding cache modality ids are stale or out of order")
    if descriptions != expected_descriptions:
        raise ValueError("embedding cache descriptions are stale")
    with np.load(cache_path, allow_pickle=False) as cache:
        cached_hashes = cache["description_sha256"].astype(str).tolist()
    if cached_hashes != expected_hashes:
        raise ValueError("embedding cache description hashes are stale")
    metadata = json.loads(Path(metadata_path).read_text())
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("embedding cache schema version is stale")
    if metadata.get("modality_ids") != ids:
        raise ValueError("embedding cache metadata modality ids are stale")
    if metadata.get("description_sha256") != expected_hashes:
        raise ValueError("embedding cache metadata description hashes are stale")
    if metadata.get("embedding_dimension") != embeddings.shape[1]:
        raise ValueError("embedding cache dimension does not match metadata")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5):
        raise ValueError("embedding cache rows are not L2-normalized")


def load_category_embedding_cache(
    path: str | Path,
) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as cache:
        modality_ids = cache["modality_ids"].astype(str).tolist()
        labels = cache["labels"].astype(str).tolist()
        embeddings = cache["embeddings"].astype(np.float32, copy=False)
        descriptions = cache["descriptions"].astype(str).tolist()
    row_count = len(modality_ids)
    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != row_count
        or len(labels) != row_count
        or len(descriptions) != row_count
    ):
        raise ValueError("invalid category embedding cache shape")
    if row_count == 0 or embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
        raise ValueError("invalid category embedding cache contents")
    if len(set(zip(modality_ids, labels, strict=True))) != row_count:
        raise ValueError("category embedding cache contains duplicate modality/label pairs")
    return modality_ids, labels, embeddings, descriptions


def validate_category_embedding_cache(
    cache_path: str | Path,
    metadata_path: str | Path,
    manifests: list[dict[str, Any]],
    catalog_dir: str | Path,
    *,
    require_exact: bool = True,
) -> None:
    modality_ids, labels, embeddings, descriptions = load_category_embedding_cache(
        cache_path
    )
    expected = category_descriptions(manifests, catalog_dir)
    expected_by_pair = {(row[0], row[1]): row[2] for row in expected}
    cached_pairs = list(zip(modality_ids, labels, strict=True))
    unknown = sorted(set(cached_pairs) - set(expected_by_pair))
    if unknown:
        raise ValueError(f"category embedding cache contains unknown labels: {unknown}")
    expected_pairs = [(row[0], row[1]) for row in expected]
    expected_descriptions = [expected_by_pair[pair] for pair in cached_pairs]
    expected_hashes = [description_sha256(text) for text in expected_descriptions]
    if require_exact and cached_pairs != expected_pairs:
        raise ValueError("category embedding cache labels are stale or out of order")
    if descriptions != expected_descriptions:
        raise ValueError("category embedding cache descriptions are stale")
    with np.load(cache_path, allow_pickle=False) as cache:
        cached_hashes = cache["description_sha256"].astype(str).tolist()
    if cached_hashes != expected_hashes:
        raise ValueError("category embedding cache description hashes are stale")
    metadata = json.loads(Path(metadata_path).read_text())
    if metadata.get("schema_version") != CATEGORY_EMBEDDING_SCHEMA_VERSION:
        raise ValueError("category embedding cache metadata schema is stale")
    if metadata.get("modality_ids") != sorted(set(modality_ids)):
        raise ValueError("category embedding cache metadata modality IDs are stale")
    if metadata.get("description_sha256") != expected_hashes:
        raise ValueError("category embedding cache metadata hashes are stale")
    if metadata.get("embedding_dimension") != embeddings.shape[1]:
        raise ValueError("category embedding cache dimension does not match metadata")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5):
        raise ValueError("category embedding cache rows are not L2-normalized")


def load_row_metadata_embedding_cache(
    path: str | Path,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    with np.load(path, allow_pickle=False) as cache:
        embeddings = cache["embeddings"].astype(np.float32, copy=False)
        modality_ids = cache["modality_ids"].astype(str).tolist()
        keys = cache["keys"].astype(str).tolist()
        descriptions = cache["descriptions"].astype(str).tolist()
    count = embeddings.shape[0] if embeddings.ndim == 2 else -1
    if count <= 0 or not (
        len(modality_ids) == len(keys) == len(descriptions) == count
    ):
        raise ValueError("invalid row-metadata embedding cache shape")
    if not np.isfinite(embeddings).all():
        raise ValueError("row-metadata embedding cache contains non-finite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5):
        raise ValueError("row-metadata embedding cache rows are not L2-normalized")
    pairs = list(zip(modality_ids, keys, strict=True))
    if len(set(pairs)) != len(pairs):
        raise ValueError("row-metadata embedding cache contains duplicate modality/key pairs")
    return embeddings, modality_ids, keys, descriptions


def load_configured_row_metadata(
    model_config: dict[str, Any],
    modality_specs: list[dict[str, Any]],
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any] | None:
    static_text = model_config.get("static_text")
    if not isinstance(static_text, dict):
        return None
    raw = static_text.get("row_metadata")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("model.static_text.row_metadata must be a mapping or false")
    if not bool(raw.get("enabled", True)):
        return None

    catalog_path = _resolve_catalog_path(
        raw.get("catalog", "modality_catalog/row_metadata.yaml"), config_path
    )
    cache_path = _resolve_catalog_path(
        raw.get("cache", "modality_catalog/cache/arctic-xs-row-metadata.npz"),
        config_path,
    )
    metadata_path = cache_path.with_suffix(".json")
    package_paths = _configured_modality_package_paths(raw, config_path)
    catalog = load_row_metadata_catalog(
        catalog_path,
        modality_specs,
        modality_packages=package_paths,
    )
    query_mode = raw.get("query", catalog["availability"]["query"])
    if not isinstance(query_mode, str) or query_mode not in ROW_METADATA_QUERY_MODES:
        raise ValueError(
            "model.static_text.row_metadata.query must be one of "
            f"{sorted(ROW_METADATA_QUERY_MODES)}"
        )
    embeddings, modality_ids, keys, descriptions = load_row_metadata_embedding_cache(
        cache_path
    )
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema_version") != ROW_METADATA_SCHEMA_VERSION:
        raise ValueError("row-metadata cache schema version is stale")
    configured_encoder = static_text.get("encoder")
    if configured_encoder is not None and metadata.get("encoder_alias") != configured_encoder:
        raise ValueError(
            f"row-metadata encoder {metadata.get('encoder_alias')!r} does not match "
            f"configured static-text encoder {configured_encoder!r}"
        )
    expected_catalog_hash = description_sha256(canonical_json(catalog))
    if metadata.get("row_metadata_catalog_sha256") != expected_catalog_hash:
        raise ValueError("row-metadata cache catalog hash is stale")

    configured_names = [spec["name"] for spec in modality_specs]
    lookup: dict[str, dict[str, int]] = {name: {} for name in configured_names}
    for index, (modality_id, key) in enumerate(zip(modality_ids, keys, strict=True)):
        if modality_id in lookup:
            lookup[modality_id][key] = index
    fallback_ids = []
    numeric_ids_by_modality: list[list[int]] = []
    max_numeric_fields = max(
        (
            sum(
                field["type"] == "numeric"
                for field in catalog["modalities"][name]
            )
            for name in configured_names
        ),
        default=0,
    )
    for name in configured_names:
        fallback = lookup[name].get(ROW_METADATA_FALLBACK_KEY)
        if fallback is None:
            raise ValueError(f"row-metadata cache lacks fallback for {name!r}")
        fallback_ids.append(fallback)
        numeric_ids = []
        for field in catalog["modalities"][name]:
            if field["type"] != "numeric":
                continue
            key = f"__NUMERIC_FIELD__:{field['column']}"
            field_id = lookup[name].get(key)
            if field_id is None:
                raise ValueError(
                    f"row-metadata cache lacks numeric field {name}.{field['column']}"
                )
            numeric_ids.append(field_id)
        numeric_ids.extend([-1] * (max_numeric_fields - len(numeric_ids)))
        numeric_ids_by_modality.append(numeric_ids)
    return {
        "catalog_path": str(catalog_path),
        "cache_path": str(cache_path),
        "encoder_alias": metadata["encoder_alias"],
        "catalog": catalog,
        "embeddings": embeddings,
        "lookup": lookup,
        "fallback_ids": np.asarray(fallback_ids, dtype=np.int64),
        "numeric_field_ids": np.asarray(numeric_ids_by_modality, dtype=np.int64),
        "query_mode": query_mode,
        "descriptions": descriptions,
    }


def _resolve_catalog_path(path: str | Path, config_path: str | Path | None) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    project_root = Path(__file__).resolve().parent
    candidates = [Path.cwd() / path, project_root / path]
    if config_path is not None:
        candidates.append(Path(config_path).resolve().parent / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (project_root / path).resolve()


def _configured_modality_package_paths(
    raw: dict[str, Any], config_path: str | Path | None
) -> list[Path]:
    packages = raw.get("modality_packages", [])
    if not isinstance(packages, list) or not all(
        isinstance(path, str) and path for path in packages
    ):
        raise ValueError("modality_packages must be a list of path strings")
    return [_resolve_catalog_path(path, config_path) for path in packages]


def load_configured_static_text_embeddings(
    model_config: dict[str, Any],
    modality_names: list[str] | tuple[str, ...],
    *,
    config_path: str | Path | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load and align a configured frozen static-description embedding cache."""
    raw = model_config.get("static_text")
    if raw is None or raw is False:
        return None, {}
    if not isinstance(raw, dict):
        raise ValueError("model.static_text must be a mapping or false")
    if not bool(raw.get("enabled", True)):
        return None, {}

    catalog_dir = _resolve_catalog_path(raw.get("catalog", "modality_catalog"), config_path)
    cache_path = _resolve_catalog_path(
        raw.get("cache", "modality_catalog/cache/minilm.npz"), config_path
    )
    metadata_path = cache_path.with_suffix(".json")
    package_paths = _configured_modality_package_paths(raw, config_path)
    manifests = load_catalog(catalog_dir, modality_packages=package_paths)
    validate_embedding_cache(
        cache_path, metadata_path, manifests, require_exact=False
    )
    cache_ids, embeddings, _descriptions = load_embedding_cache(cache_path)
    cache_metadata = json.loads(metadata_path.read_text())

    configured_encoder = raw.get("encoder")
    if configured_encoder is not None and cache_metadata.get("encoder_alias") != configured_encoder:
        raise ValueError(
            f"configured static-text encoder {configured_encoder!r} does not match "
            f"cache encoder {cache_metadata.get('encoder_alias')!r}"
        )
    by_id = {modality_id: index for index, modality_id in enumerate(cache_ids)}
    missing = [name for name in modality_names if name not in by_id]
    if missing:
        raise ValueError(f"static-text cache is missing configured modalities: {missing}")
    aligned = embeddings[[by_id[name] for name in modality_names]].copy()
    raw_projection = raw.get("projection", "linear")
    if isinstance(raw_projection, str):
        projection = {"type": raw_projection}
    elif isinstance(raw_projection, dict):
        projection = dict(raw_projection)
    else:
        raise ValueError("model.static_text.projection must be a string or mapping")
    projection_type = str(projection.get("type", "linear"))
    if projection_type not in STATIC_TEXT_PROJECTION_TYPES:
        raise ValueError(
            "model.static_text.projection.type must be one of "
            f"{sorted(STATIC_TEXT_PROJECTION_TYPES)}, got {projection_type!r}"
        )
    unknown_projection_keys = set(projection) - {
        "type",
        "hidden_dims",
        "activation",
        "dropout",
    }
    if unknown_projection_keys:
        raise ValueError(
            "unknown model.static_text.projection options: "
            f"{sorted(unknown_projection_keys)}"
        )
    if projection_type == "linear":
        linear_only = set(projection) - {"type"}
        if linear_only:
            raise ValueError(
                "linear model.static_text.projection does not accept MLP options: "
                f"{sorted(linear_only)}"
            )
        projection = {"type": "linear"}
    else:
        hidden_dims = projection.get("hidden_dims")
        if not isinstance(hidden_dims, list) or not hidden_dims:
            raise ValueError(
                "MLP model.static_text.projection.hidden_dims must be a non-empty list"
            )
        if any(not isinstance(width, int) or isinstance(width, bool) or width <= 0 for width in hidden_dims):
            raise ValueError(
                "MLP model.static_text.projection.hidden_dims must contain positive integers"
            )
        activation = str(projection.get("activation", "gelu"))
        if activation not in STATIC_TEXT_PROJECTION_ACTIVATIONS:
            raise ValueError(
                "model.static_text.projection.activation must be one of "
                f"{sorted(STATIC_TEXT_PROJECTION_ACTIVATIONS)}, got {activation!r}"
            )
        projection_dropout = projection.get("dropout", 0.0)
        if (
            not isinstance(projection_dropout, (int, float))
            or isinstance(projection_dropout, bool)
            or not np.isfinite(projection_dropout)
            or not 0.0 <= float(projection_dropout) < 1.0
        ):
            raise ValueError(
                "model.static_text.projection.dropout must be finite and in [0, 1)"
            )
        projection = {
            "type": "mlp",
            "hidden_dims": list(hidden_dims),
            "activation": activation,
            "dropout": float(projection_dropout),
        }

    settings = {
        "encoder_alias": cache_metadata["encoder_alias"],
        "cache_path": str(cache_path),
        "gate_init": float(raw.get("gate_init", 0.0)),
        "projection": projection,
    }
    if not np.isfinite(settings["gate_init"]):
        raise ValueError("model.static_text.gate_init must be finite")
    return aligned, settings


def load_configured_category_candidate_embeddings(
    model_config: dict[str, Any],
    categories_by_modality: dict[str, tuple[str, ...]],
    *,
    config_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load frozen candidate embeddings aligned to fitted categorical codecs."""
    raw = model_config.get("category_candidates")
    if not isinstance(raw, dict):
        raise ValueError(
            "model.category_candidates must be a mapping when "
            "categorical_decoder='shared_candidate'"
        )
    catalog_dir = _resolve_catalog_path(
        raw.get("catalog", "modality_catalog"), config_path
    )
    cache_path = _resolve_catalog_path(
        raw.get(
            "cache",
            "modality_catalog/cache/embeddinggemma-300m-categories.npz",
        ),
        config_path,
    )
    metadata_path = cache_path.with_suffix(".json")
    package_paths = _configured_modality_package_paths(raw, config_path)
    manifests = load_catalog(catalog_dir, modality_packages=package_paths)
    validate_category_embedding_cache(
        cache_path,
        metadata_path,
        manifests,
        catalog_dir,
        require_exact=False,
    )
    modality_ids, labels, embeddings, _descriptions = load_category_embedding_cache(
        cache_path
    )
    metadata = json.loads(metadata_path.read_text())
    configured_encoder = raw.get("encoder")
    if (
        configured_encoder is not None
        and metadata.get("encoder_alias") != configured_encoder
    ):
        raise ValueError(
            f"category candidate encoder {metadata.get('encoder_alias')!r} does not "
            f"match configured encoder {configured_encoder!r}"
        )
    lookup: dict[str, dict[str, int]] = {}
    for index, (modality_id, label) in enumerate(
        zip(modality_ids, labels, strict=True)
    ):
        lookup.setdefault(modality_id, {})[label] = index
    aligned: dict[str, np.ndarray] = {}
    for modality_id, codec_labels in categories_by_modality.items():
        cached = lookup.get(modality_id, {})
        missing = sorted(set(codec_labels) - set(cached))
        extra = sorted(set(cached) - set(codec_labels))
        if missing or extra:
            raise ValueError(
                f"{modality_id}: category cache/codec mismatch: "
                f"missing={missing}, extra={extra}"
            )
        aligned[modality_id] = embeddings[
            [cached[label] for label in codec_labels]
        ].copy()
    return aligned, {
        "encoder_alias": metadata["encoder_alias"],
        "cache_path": str(cache_path),
        "candidate_count": sum(len(labels) for labels in categories_by_modality.values()),
        "embedding_dimension": int(embeddings.shape[1]),
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
