from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from modality_catalog import (
    ROW_METADATA_FALLBACK_KEY,
    ROW_METADATA_SCHEMA_VERSION,
    canonical_json,
    description_sha256,
    load_catalog,
    load_embedding_cache,
    load_row_metadata_catalog,
    normalize_row_metadata_value,
    render_description,
    render_row_metadata_description,
    row_metadata_key,
)
from scripts.build_modality_embeddings import ENCODERS, encoder_prompt
from train import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cached encoder embeddings for allowlisted row metadata"
    )
    parser.add_argument("--config", default="configs/text_ablations/v01_text_snowflake.yaml")
    parser.add_argument("--catalog", default="modality_catalog")
    parser.add_argument("--row-catalog", default="modality_catalog/row_metadata.yaml")
    parser.add_argument("--modality-package", action="append", default=[])
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default="arctic-xs")
    parser.add_argument("--static-cache")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def normalized_combinations(
    path: str | Path,
    fields: list[dict[str, str]],
    missing_value: str,
) -> list[tuple[str, ...]]:
    if not fields:
        return []
    fields = [field for field in fields if field["type"] == "categorical"]
    if not fields:
        return []
    columns = [field["column"] for field in fields]
    frame = pd.read_parquet(path, columns=columns)
    for column in columns:
        frame[column] = frame[column].map(
            lambda value: normalize_row_metadata_value(value, missing_value)
        )
    combinations = {
        tuple(row)
        for row in frame.drop_duplicates().itertuples(index=False, name=None)
    }
    return sorted(combinations)


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    specs = config["data"]["modalities"]
    manifests = load_catalog(
        args.catalog, modality_packages=args.modality_package
    )
    manifest_by_id = {manifest["id"]: manifest for manifest in manifests}
    row_catalog = load_row_metadata_catalog(
        args.row_catalog,
        specs,
        modality_packages=args.modality_package,
    )
    static_cache = Path(
        args.static_cache or f"modality_catalog/cache/{args.encoder}.npz"
    )
    output = Path(
        args.output or f"modality_catalog/cache/{args.encoder}-row-metadata.npz"
    )
    static_ids, static_embeddings, static_descriptions = load_embedding_cache(static_cache)
    static_by_id = {name: index for index, name in enumerate(static_ids)}

    modality_ids: list[str] = []
    keys: list[str] = []
    descriptions: list[str] = []
    fallback_positions: list[int] = []
    counts: dict[str, int] = {}
    for spec in specs:
        name = spec["name"]
        if name not in manifest_by_id or name not in static_by_id:
            raise ValueError(f"missing static catalog/cache entry for {name!r}")
        fields = row_catalog["modalities"][name]
        categorical_fields = [field for field in fields if field["type"] == "categorical"]
        numeric_fields = [field for field in fields if field["type"] == "numeric"]
        static_description = render_description(manifest_by_id[name])
        if static_description != static_descriptions[static_by_id[name]]:
            raise ValueError(f"static description cache is stale for {name!r}")

        fallback_positions.append(len(descriptions))
        modality_ids.append(name)
        keys.append(ROW_METADATA_FALLBACK_KEY)
        descriptions.append(static_description)
        combinations = normalized_combinations(
            spec["path"], fields, row_catalog["missing_value"]
        )
        for values in combinations:
            modality_ids.append(name)
            keys.append(row_metadata_key(values))
            descriptions.append(
                render_row_metadata_description(
                    static_description, categorical_fields, values
                )
            )
        for field in numeric_fields:
            modality_ids.append(name)
            keys.append(f"__NUMERIC_FIELD__:{field['column']}")
            descriptions.append(
                f"{static_description} Numeric observation metadata field: "
                f"{field['label']}. The normalized numeric value is supplied separately."
            )
        counts[name] = 1 + len(combinations) + len(numeric_fields)

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("sentence-transformers is required to build row metadata embeddings") from exc

    encoder_alias = args.encoder
    encoder = ENCODERS[encoder_alias]
    model = SentenceTransformer(
        encoder["model"],
        revision=encoder["revision"],
        device=args.device,
        model_kwargs=encoder.get("model_kwargs"),
        config_kwargs=encoder.get("config_kwargs"),
    )
    prompt_name, prompt = encoder_prompt(model, encoder)
    tokenized = model.tokenizer([(prompt or "") + text for text in descriptions], truncation=False)
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    max_length = int(model.max_seq_length)
    too_long = [index for index, length in enumerate(lengths) if length > max_length]
    if too_long:
        examples = [f"{modality_ids[i]}:{lengths[i]}" for i in too_long[:10]]
        raise ValueError(f"row descriptions exceed encoder max length {max_length}: {examples}")

    embeddings = model.encode(
        descriptions,
        prompt_name=prompt_name,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("encoder produced non-finite or zero-norm embeddings")
    embeddings /= norms
    for spec, position in zip(specs, fallback_positions, strict=True):
        embeddings[position] = static_embeddings[static_by_id[spec["name"]]]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        embeddings=embeddings,
        modality_ids=np.asarray(modality_ids),
        keys=np.asarray(keys),
        descriptions=np.asarray(descriptions),
    )
    metadata = {
        "schema_version": ROW_METADATA_SCHEMA_VERSION,
        "encoder_alias": encoder_alias,
        "encoder_model": encoder["model"],
        "encoder_revision": encoder["revision"],
        "prompt_name": prompt_name,
        "prompt": prompt,
        "config_kwargs": encoder.get("config_kwargs"),
        "normalize_embeddings": True,
        "embedding_dimension": int(embeddings.shape[1]),
        "entry_count": int(embeddings.shape[0]),
        "entry_counts_by_modality": counts,
        "maximum_description_tokens": max(lengths),
        "max_sequence_length": max_length,
        "row_metadata_catalog_sha256": description_sha256(canonical_json(row_catalog)),
        "sentence_transformers_version": sentence_transformers.__version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {output} shape={embeddings.shape}")
    print(f"wrote {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
