#!/usr/bin/env bash
# Install the environment, paper inputs and pinned text encoder on shared storage.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked --python 3.12 --extra modality-embeddings
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from scripts.build_modality_embeddings import ENCODERS

snapshot = Path(os.environ.get("TE_DATA_DIR", "../transparent-earth-data"))
repo = os.environ.get("TE_DATA_REPO")
if repo:
    snapshot_download(repo, repo_type="dataset",
                      revision="0f9776c1cc3f5651247c2d642129f4b248c903d9",
                      local_dir=snapshot)
elif not (snapshot / "SHA256SUMS").is_file():
    raise SystemExit(f"No dataset at {snapshot}. Set TE_DATA_DIR or TE_DATA_REPO.")
encoder = ENCODERS["embeddinggemma-2"]
print(snapshot_download(encoder["model"], revision=encoder["revision"]))
PY
uv run --no-sync python scripts/install_data.py "${TE_DATA_DIR:-../transparent-earth-data}"
