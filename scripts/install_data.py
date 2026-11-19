"""Verify a Transparent Earth data snapshot and install its files into this checkout."""
import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    manifest = ROOT / "data.sha256"
    if (args.snapshot / "SHA256SUMS").read_bytes() != manifest.read_bytes():
        parser.error("The snapshot manifest differs from the one pinned by this checkout.")
    entries = manifest.read_text().splitlines()
    for entry in entries:
        expected, relative = entry.split("  ", 1)
        source, target = args.snapshot / relative, ROOT / relative
        if target.exists():
            if checksum(target) != expected:
                parser.error(f"Existing file has unexpected contents: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            if checksum(temporary) != expected:
                parser.error(f"Checksum mismatch: {source}")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Installed and verified {len(entries)} files.")


if __name__ == "__main__":
    main()
