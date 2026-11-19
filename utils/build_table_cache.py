#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

from table_cache import configured_table_cache_path, write_table_cache
from train import build_train_dataset, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a compact mmap-compatible modality table cache."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    cache_path = configured_table_cache_path(config, config_path=config_path)
    if cache_path is None:
        raise ValueError("config must define data.table_cache.path")
    if cache_path.exists() and not args.force:
        raise FileExistsError(
            f"table cache already exists: {cache_path}; pass --force to replace it atomically"
        )

    start = time.perf_counter()
    # Cache construction only materializes modality tables and codecs. It does
    # not issue spatial queries, so requiring a running node-local index service
    # here is both unnecessary and circular: the service itself consumes the
    # completed table cache. Use the inert in-process backend together with
    # prebuild_context_trees=False, while signing the output with the original
    # unmodified configuration below.
    build_config = copy.deepcopy(config)
    build_config["data"]["spatial_index"] = {"backend": "in_process_kdtree"}
    dataset = build_train_dataset(
        build_config,
        diagnostics=True,
        config_path=config_path,
        use_table_cache=False,
        prebuild_context_trees=False,
    )
    built = time.perf_counter()
    destination = write_table_cache(
        cache_path,
        dataset.tables,
        config,
        dataset.row_metadata_resources,
    )
    finished = time.perf_counter()
    print(
        f"table_cache={destination} size_gib={destination.stat().st_size / 1024**3:.3f} "
        f"build_seconds={built - start:.3f} write_seconds={finished - built:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
