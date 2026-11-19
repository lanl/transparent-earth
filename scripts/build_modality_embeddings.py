from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modality_catalog import (
    SCHEMA_VERSION,
    canonical_json,
    description_sha256,
    load_catalog,
    render_description,
    validate_config_coverage,
)
from train import load_config


ENCODERS = {
    "arctic-xs": {
        "model": "Snowflake/snowflake-arctic-embed-xs",
        "revision": "7b4087084dc0bcd3258b808168d891794ff2b95a",
    },
    "minilm": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "826711e54e001c83835913827a843d8dd0a1def9",
    },
    "harrier-270m": {
        "model": "microsoft/harrier-oss-v1-270m",
        "revision": "31de22b673913c7d658c0f03f792d77c2dcf8ebd",
        "model_kwargs": {"dtype": "auto"},
    },
    "embeddinggemma-300m": {
        "model": "google/embeddinggemma-300m",
        "revision": "57c266a740f537b4dc058e1b0cda161fd15afa75",
        "model_kwargs": {"dtype": "auto"},
    },
    "embeddinggemma-2": {
        "model": "google/embeddinggemma-2",
        "revision": "914f7f89142e33e77833254d9c9b90c3cef7303b",
        "model_kwargs": {"dtype": "auto"},
        "config_kwargs": {"vision_config": None, "audio_config": None},
        # Match the unprefixed EmbeddingGemma 1 baseline for the V05 ablation.
        "prompt_name": None,
    },
}


def encoder_prompt(model, encoder):
    """Use one symmetric task prefix for every family of cached descriptions."""
    name = encoder.get("prompt_name")
    return name, model.prompts[name] if name is not None else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic cached modality embeddings")
    parser.add_argument("--catalog", default="modality_catalog")
    parser.add_argument("--modality-package", action="append", default=[])
    parser.add_argument("--config", default="configs/pretrain_finetune/base_model.yaml")
    parser.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    parser.add_argument("--output-dir", default="modality_catalog/cache")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifests = load_catalog(
        args.catalog, modality_packages=args.modality_package
    )
    config = load_config(Path(args.config))
    # Prepared benchmark tables may use a column alias for the same semantic
    # modality (for example ``bathymetry_m`` versus the catalog source's
    # ``ocean_topography_m``). Static text depends on identity and target kind,
    # not the physical parquet column name.
    validate_config_coverage(manifests, config, validate_target_columns=False)
    descriptions = [render_description(manifest) for manifest in manifests]

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is required only to build caches; install the modality-embeddings extra"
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
    prompt_name, prompt = encoder_prompt(model, encoder)
    tokenized = model.tokenizer([(prompt or "") + text for text in descriptions], truncation=False)
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    max_length = int(model.max_seq_length)
    too_long = [manifests[i]["id"] for i, length in enumerate(lengths) if length > max_length]
    if too_long:
        raise ValueError(f"descriptions exceed encoder max length {max_length}: {too_long}")

    embeddings = model.encode(
        descriptions,
        prompt_name=prompt_name,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    # Some encoders perform their packaged normalization in bfloat16. Re-normalize
    # after conversion so every checked-in cache obeys the same float32 contract.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0.0):
        raise ValueError("encoder produced non-finite or zero-norm embeddings")
    embeddings /= norms
    ids = [manifest["id"] for manifest in manifests]
    hashes = [description_sha256(description) for description in descriptions]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / f"{args.encoder}.npz"
    metadata_path = output_dir / f"{args.encoder}.json"
    np.savez_compressed(
        cache_path,
        ids=np.asarray(ids),
        embeddings=embeddings,
        descriptions=np.asarray(descriptions),
        description_sha256=np.asarray(hashes),
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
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
        "modality_ids": ids,
        "description_sha256": hashes,
        "catalog_sha256": description_sha256(canonical_json(dict(zip(ids, hashes, strict=True)))),
        "sentence_transformers_version": sentence_transformers.__version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {cache_path} shape={embeddings.shape}")
    print(f"wrote {metadata_path}")


if __name__ == "__main__":
    main()
