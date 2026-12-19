"""Download selected ClueProbe files from Hugging Face and verify them locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "labels": ("dataset", "datasets/labels"),
    "adapters": ("model", "models"),
    "results": ("dataset", "results/hub"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def install(root, name, checksum, fetch):
    dest = root / name
    if not dest.resolve().is_relative_to(root.resolve()) or dest.is_symlink():
        raise ValueError(f"Unsafe destination: {dest}")
    if dest.exists():
        if digest(dest) != checksum:
            raise ValueError(f"Existing file differs: {dest}")
        return
    source = fetch(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        temp = Path(work) / "download"
        shutil.copyfile(source, temp)
        if digest(temp) != checksum:
            raise ValueError(f"Checksum mismatch: {name}")
        os.link(temp, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource", choices=[*GROUPS, "all"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/downloads.json").read_text())
    selected = list(GROUPS) if args.resource == "all" else [args.resource]
    for group in selected:
        spec = manifest[group]
        spec["repo"] = os.getenv(group.upper() + "_REPO") or spec["repo"]
        print(group, len(spec["files"]), "files ->", GROUPS[group][1])
        if not args.dry_run and not spec["repo"]:
            parser.error(f"Set {group.upper()}_REPO to the published Hub repository ID")
    if args.dry_run:
        return
    from huggingface_hub import hf_hub_download
    for group in selected:
        kind, folder = GROUPS[group]
        spec = manifest[group]
        for name, sha in spec["files"].items():
            install(ROOT / folder, name, sha, lambda filename: hf_hub_download(
                repo_id=spec["repo"], repo_type=kind, filename=filename))
        print(f"Verified {group}")


if __name__ == "__main__":
    main()
