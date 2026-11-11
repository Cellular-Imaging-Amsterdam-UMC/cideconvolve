#!/usr/bin/env python3
"""Package the full external application and SIF without datasets or local state."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "cideconvolve"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="New uncompressed .tar bundle")
    parser.add_argument("--image", type=Path, default=ROOT / "gui/ondemand/containers/cideconvolve-gui.sif")
    parser.add_argument("--source-only", action="store_true", help="Retain the exact matching SIF at the destination")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Missing SIF: {args.image}")
    if args.output.suffix != ".tar":
        parser.error("Use a .tar output; the SIF is already compressed")
    # Explicit application paths plus Git ignore rules exclude data, compiled local
    # caches, personal GUI state, environments, .git and unrelated tools.
    result = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--",
         "core", "cideconvolve_io", "gui", "docs", "docker/cuda_smoke.py",
         "README.md", "LICENSE", "config.yaml", "requirements_gui.txt", ".gitattributes", ".gitignore"],
        check=True, capture_output=True,
    )
    names = sorted(set(filter(None, result.stdout.decode("utf-8").split("\0"))))
    excluded_parts = {"__pycache__", "_build", ".pytest_cache", ".gui_deconvolve_state.json", ".last_settings.json"}
    files = [(ROOT / name, name) for name in names
             if (ROOT / name).is_file() and not excluded_parts.intersection(Path(name).parts)]
    if not any(name == "gui/ondemand/start.sh" for _, name in files):
        parser.error("Missing deployment source")
    checksums = []
    image_relative = "gui/ondemand/containers/cideconvolve-gui.sif"
    image_hash = digest(args.image)
    if args.source_only:
        checksums.append(f"{image_hash}  {image_relative}\n")
    else:
        files.append((args.image, image_relative))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                            check=True, capture_output=True, text=True).stdout
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "x") as archive:
        for path, relative in files:
            if path.is_symlink():
                raise ValueError(f"Refusing symlink: {relative}")
            checksums.append(f"{digest(path)}  {relative}\n")
            info = archive.gettarinfo(str(path), arcname=f"{PREFIX}/{relative}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if path.suffix == ".sh" else 0o644
            with path.open("rb") as handle:
                archive.addfile(info, handle)
        metadata = json.dumps({"base_commit": commit, "working_tree_changes": status.splitlines(),
                               "sif_sha256": image_hash, "source_only": args.source_only}, indent=2).encode()
        for name, payload in (("BUILD-INFO.json", metadata),):
            checksums.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
            info = tarfile.TarInfo(f"{PREFIX}/{name}")
            info.size, info.mode = len(payload), 0o644
            archive.addfile(info, io.BytesIO(payload))
        payload = "".join(checksums).encode()
        info = tarfile.TarInfo(f"{PREFIX}/SHA256SUMS")
        info.size, info.mode = len(payload), 0o644
        archive.addfile(info, io.BytesIO(payload))
    args.output.with_suffix(".tar.sha256").write_text(
        f"{digest(args.output)}  {args.output.name}\n", encoding="utf-8")
    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes, {len(files)} files)")


if __name__ == "__main__":
    main()
