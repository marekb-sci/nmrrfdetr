"""Small, verified transfers for the Colab CLI. Uses only the standard library."""

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

PART_SIZE = 32 * 1024**2


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pack(root, files, directory):
    """The CLI buffers a whole file. Bound the size of each upload or download."""
    root, directory = Path(root), Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    archive = directory / "bundle.tar"
    with tarfile.open(archive, "w") as tar:
        for name in files:
            path = root / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected a regular file at {path}")
            tar.add(path, arcname=str(name), recursive=False)
    parts = []
    with archive.open("rb") as source:
        while chunk := source.read(PART_SIZE):
            name = f"part-{len(parts):04d}.bin"
            (directory / name).write_bytes(chunk)
            parts.append(name)
    manifest = {"parts": parts, "sha256": digest(archive)}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    archive.unlink()
    return parts


def part_names(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    names = manifest["parts"]
    if not names or names != [f"part-{i:04d}.bin" for i in range(len(names))]:
        raise ValueError("Invalid transfer manifest")
    return names


def unpack(directory, destination):
    directory, destination = Path(directory), Path(destination)
    archive = directory / "bundle.tar"
    with archive.open("wb") as target:
        for name in part_names(directory):
            with (directory / name).open("rb") as source:
                shutil.copyfileobj(source, target)
    expected = json.loads((directory / "manifest.json").read_text())["sha256"]
    if digest(archive) != expected:
        raise ValueError("Transferred files failed the SHA-256 check")
    with tarfile.open(archive) as tar:
        for member in tar:
            if (
                not member.isfile()
                or Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
            ):
                raise ValueError(f"Unexpected member {member.name}")
        tar.extractall(destination, filter="data")
    archive.unlink()
