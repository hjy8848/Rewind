"""Install only the official training split from AppWorld's public minimal data bundle."""

import argparse
import io
import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def prepare(bundle: Path, root: Path) -> dict:
    from appworld.common.constants import DATA_VERSION, PASSWORD, SALT
    from appworld.common.crypto import decrypt_bytes
    from appworld.task import remove_tag

    destination = root / "data"
    if destination.exists():
        raise FileExistsError(f"Data already exists at {destination}")
    root.mkdir(parents=True, exist_ok=True)
    raw = bundle.read_bytes()
    with ZipFile(io.BytesIO(decrypt_bytes(raw, PASSWORD, SALT))) as archive:
        version = archive.read("data/version.txt").decode().strip()
        if version != DATA_VERSION:
            raise ValueError(f"Expected AppWorld data {DATA_VERSION}, got {version}")
        train = archive.read("data/datasets/train.txt").decode()
        ids = {remove_tag(line.strip()) for line in train.splitlines() if line.strip()}
        if not ids:
            raise ValueError("Empty official train split")
        present = set()
        with tempfile.TemporaryDirectory(dir=root) as staging:
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe AppWorld bundle path {path}")
                parts = path.parts
                root_file = len(parts) == 2 and parts[0] == "data"
                shared = parts[:2] in (("data", "base_dbs"), ("data", "api_docs"))
                task = parts[:2] == ("data", "tasks") and len(parts) >= 3 and parts[2] in ids
                if root_file or shared or task or parts == ("data", "datasets", "train.txt"):
                    archive.extract(member, staging)
                if task and parts[-2:] == ("ground_truth", "compiled_solution.py"):
                    present.add(parts[2])
            if present != ids:
                raise ValueError("Official bundle is missing compiled training references")
            metadata = {"data_version": version, "bundle_sha256": sha256(raw).hexdigest(),
                        "train_tasks": len(ids)}
            staging_data = Path(staging) / "data"
            (staging_data / "rewind_source.json").write_text(json.dumps(metadata, indent=2) + "\n")
            shutil.move(staging_data, destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.bundle, args.root), sort_keys=True))


if __name__ == "__main__":
    main()
