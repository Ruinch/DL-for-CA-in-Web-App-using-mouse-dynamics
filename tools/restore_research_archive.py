"""Inspect and restore prior project archives without replacing existing files.

Uses only the Python standard library. Inspection never executes archived code.
Run inspection first; --apply restores only missing files after a full preflight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile


MAX_FILES = 5000
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024
BLOCKED_NAMES = {"git", "agents", "codex", "aws", "venv", "node_modules", "assignment1", "assignment2"}
BLOCKED_FILES = {".gitignore", ".gitattributes", ".gitmodules"}
RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_relative_path(name: str) -> Path:
    """Reject traversal, Windows alternate streams, protected folders and devices."""
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    if normalized.startswith("/") or not normalized or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"Unsafe archive path: {name!r}")
    for part in parts:
        canonical = re.sub(r"[^a-z0-9]", "", part.casefold())
        if canonical in BLOCKED_NAMES or part.casefold() in BLOCKED_FILES or ":" in part or part.endswith((" ", ".")):
            raise ValueError(f"Protected or unsafe archive path: {name!r}")
        if part.split(".")[0].casefold() in RESERVED_NAMES:
            raise ValueError(f"Reserved Windows filename: {name!r}")
        if any(c in part for c in '<>"|?*') or any(ord(c) < 32 for c in part):
            raise ValueError(f"Invalid filename: {name!r}")
    return Path(*PurePosixPath(normalized).parts)


def validated_root(root: Path) -> Path:
    root = Path(os.path.abspath(root))
    current = Path(root.anchor)
    for part in root.parts[1:]:
        canonical = re.sub(r"[^a-z0-9]", "", part.casefold())
        if canonical in BLOCKED_NAMES:
            raise ValueError(f"Protected destination root: {root}")
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"Linked destination root: {root}")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Project root must be a directory")
    return root


def checked_target(root: Path, relative: Path) -> Path:
    """Do not follow a symlink or Windows junction into another directory."""
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"Refusing linked destination: {relative}")
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Destination escapes project: {relative}")
    return target


def plan_restore(archive: Path, root: Path) -> tuple[dict, list[tuple[Path, bytes]]]:
    root = validated_root(root)
    rows, pending, seen = [], [], set()
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        if len(entries) > MAX_FILES or sum(x.file_size for x in entries) > MAX_TOTAL_BYTES:
            raise ValueError("Archive exceeds restoration size limits")
        for entry in entries:
            relative = safe_relative_path(entry.filename.rstrip("/") if entry.is_dir() else entry.filename)
            if entry.is_dir():
                checked_target(root, relative)
                continue
            key = relative.as_posix().casefold()
            if key in seen:
                raise ValueError(f"Duplicate archive destination: {relative}")
            seen.add(key)
            if stat.S_IFMT(entry.external_attr >> 16) == stat.S_IFLNK:
                raise ValueError(f"Archive contains a symbolic link: {relative}")
            if entry.flag_bits & 1 or entry.file_size > MAX_FILE_BYTES:
                raise ValueError(f"Encrypted or oversized archive member: {relative}")
            target = checked_target(root, relative)
            data = package.read(entry)  # Also checks ZIP CRC before any mutation.
            if target.exists() and not target.is_file():
                raise ValueError(f"Destination is not a file: {relative}")
            for ancestor in target.parents:
                if ancestor == root:
                    break
                if ancestor.exists() and not ancestor.is_dir():
                    raise ValueError(f"Destination parent is not a directory: {relative}")
            status = "new"
            if target.exists():
                status = "identical" if sha256(target.read_bytes()) == sha256(data) else "conflict"
            rows.append({"path": relative.as_posix(), "bytes": len(data), "sha256": sha256(data), "status": status})
            if status == "new":
                pending.append((relative, data))
    file_names = {x["path"].casefold() for x in rows}
    for name in file_names:
        parts = name.split("/")
        if any("/".join(parts[:i]) in file_names for i in range(1, len(parts))):
            raise ValueError("Archive contains a file used as a directory")
    return {"archive": archive.name, "sha256": sha256(archive.read_bytes()), "files": rows}, pending


def restore(archive: Path, root: Path, apply: bool = False) -> dict:
    root = validated_root(root)
    report, pending = plan_restore(archive, root)
    conflicts = [row["path"] for row in report["files"] if row["status"] == "conflict"]
    report["applied"] = False
    if apply and conflicts:
        raise ValueError("No files written. Review existing-file conflicts: " + ", ".join(conflicts))
    if apply:
        created = []
        try:
            for relative, data in pending:
                target = checked_target(root, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    created.append(target)
                    output.write(data)
            report["applied"] = True
        except Exception:
            for target in reversed(created):
                target.unlink(missing_ok=True)
            raise
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--apply", action="store_true", help="Restore new files after complete validation")
    args = parser.parse_args()
    try:
        print(json.dumps(restore(args.archive, args.root, args.apply), indent=2))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Restoration stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
