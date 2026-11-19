from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from modality_catalog import (
    CATEGORY_EMBEDDING_SCHEMA_VERSION,
    canonical_json,
    category_descriptions,
    description_sha256,
    load_catalog,
    validate_config_coverage,
)
from scripts.build_modality_embeddings import ENCODERS, encoder_prompt
from train import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic frozen categorical-candidate embeddings"
    )
    parser.add_argument("--catalog", default="modality_catalog")
    parser.add_argument("--modality-package", action="append", default=[])
    parser.add_argument("--config", required=True)
    parser.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    parser.add_argument("--output-dir", default="modality_catalog/cache")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def configured_category_labels(config_path: str | Path) -> dict[str, tuple[str, ...]]:
    config = load_config(Path(config_path))
    result = {}
    for spec in config["data"]["modalities"]:
        if spec["target_kind"] != "categorical":
            continue
        values = pd.read_parquet(spec["path"], columns=[spec["target_col"]])[
            spec["target_col"]
        ]
        result[spec["name"]] = tuple(sorted(set(values.astype(str).tolist())))
    return result


def main() -> None:
    args = parse_args()
    manifests = load_catalog(
        args.catalog, modality_packages=args.modality_package
    )
    config = load_config(Path(args.config))
    validate_config_coverage(manifests, config, validate_target_columns=False)
    rows = category_descriptions(manifests, args.catalog)
    by_modality: dict[str, list[str]] = {}
    for modality_id, label, _description in rows:
        by_modality.setdefault(modality_id, []).append(label)
    configured = configured_category_labels(args.config)
    for modality_id, labels in configured.items():
        catalog_labels = tuple(by_modality.get(modality_id, ()))
        if catalog_labels != labels:
            missing = sorted(set(labels) - set(catalog_labels))
            extra = sorted(set(catalog_labels) - set(labels))
            raise ValueError(
                f"{modality_id}: catalog/configured category mismatch: "
                f"missing={missing}, extra={extra}"
            )

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is required only to build caches; install the "
            "modality-embeddings extra"
        ) from exc

    encoder = ENCODERS[args.encoder]
    model = SentenceTransformer(
        encoder["model"],
        revision=encoder["revision"],
        device=args.device,
        model_kwargs=encoder.get("model_kwargs"),
        config_kwargs=encoder.get("config_kwargs"),
    )
    pooling_config = next(
        (
            module.get_config_dict()
            for module in model.children()
            if type(module).__name__ == "Pooling"
        ),
        None,
    )
    if pooling_config is None:
        raise ValueError("encoder has no Sentence Transformers pooling module")
    descriptions = [row[2] for row in rows]
    prompt_name, prompt = encoder_prompt(model, encoder)
    tokenized = model.tokenizer([(prompt or "") + text for text in descriptions], truncation=False)
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    max_length = int(model.max_seq_length)
    too_long = [
        f"{rows[index][0]}/{rows[index][1]}"
        for index, length in enumerate(lengths)
        if length > max_length
    ]
    if too_long:
        raise ValueError(
            f"category descriptions exceed encoder max length {max_length}: {too_long}"
        )
    embeddings = model.encode(
        descriptions,
        prompt_name=prompt_name,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("encoder produced non-finite or zero-norm embeddings")
    embeddings /= norms

    modality_ids = [row[0] for row in rows]
    labels = [row[1] for row in rows]
    hashes = [description_sha256(description) for description in descriptions]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / f"{args.encoder}-categories.npz"
    metadata_path = output_dir / f"{args.encoder}-categories.json"
    np.savez_compressed(
        cache_path,
        modality_ids=np.asarray(modality_ids),
        labels=np.asarray(labels),
        embeddings=embeddings,
        descriptions=np.asarray(descriptions),
        description_sha256=np.asarray(hashes),
    )
    unique_modality_ids = sorted(set(modality_ids))
    metadata = {
        "schema_version": CATEGORY_EMBEDDING_SCHEMA_VERSION,
        "encoder_alias": args.encoder,
        "encoder_model": encoder["model"],
        "encoder_revision": encoder["revision"],
        "pooling": pooling_config,
        "prompt_name": prompt_name,
        "prompt": prompt,
        "config_kwargs": encoder.get("config_kwargs"),
        "normalize_embeddings": True,
        "embedding_dimension": int(embeddings.shape[1]),
        "max_sequence_length": max_length,
        "maximum_description_tokens": max(lengths),
        "candidate_count": len(rows),
        "modality_ids": unique_modality_ids,
        "description_sha256": hashes,
        "catalog_sha256": description_sha256(
            canonical_json(
                {
                    f"{modality_id}/{label}": hash_value
                    for modality_id, label, hash_value in zip(
                        modality_ids, labels, hashes, strict=True
                    )
                }
            )
        ),
        "sentence_transformers_version": sentence_transformers.__version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {cache_path} shape={embeddings.shape}")
    print(f"wrote {metadata_path}")


if __name__ == "__main__":
    main()
