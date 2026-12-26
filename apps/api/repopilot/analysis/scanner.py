"""Robust repository scanner with ignore rules (including .gitignore parsing) and content hashing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
import fnmatch

from repopilot.analysis.profile import (
    IGNORED_DIRECTORIES,
    LANGUAGES_BY_SUFFIX,
    MAX_FILE_BYTES,
    SourceFile,
    count_lines,
    is_ignored,
)


@dataclass(frozen=True, slots=True)
class ScannedFile:
    """A scanned source file with content hash for incremental indexing."""

    path: str  # repo-relative forward-slashed
    language: str | None
    size_bytes: int
    lines: int
    content_hash: str
    content: str


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Result of scanning a repository."""

    root: Path
    files: tuple[ScannedFile, ...]
    skipped_files: int
    ignored_patterns: tuple[str, ...]


def parse_gitignore(root: Path) -> list[str]:
    """Parse .gitignore file if present, returning relative glob/pattern rules."""
    gitignore_path = root / ".gitignore"
    patterns: list[str] = []
    if not gitignore_path.is_file():
        return patterns
    try:
        text = gitignore_path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "#" in line:
                line = line.split("#", 1)[0].strip()
            patterns.append(line)
    except OSError:
        pass
    return patterns


def matches_custom_ignore(rel_path: str, patterns: list[str]) -> bool:
    """Check if relative path matches any custom gitignore pattern."""
    parts = rel_path.split("/")
    for pattern in patterns:
        clean_pat = pattern.rstrip("/")
        if fnmatch.fnmatch(rel_path, clean_pat) or fnmatch.fnmatch(rel_path, f"*/{clean_pat}*"):
            return True
        if any(fnmatch.fnmatch(p, clean_pat) for p in parts):
            return True
        if pattern.endswith("/") and any(fnmatch.fnmatch(p, clean_pat) for p in parts):
            return True
    return False


def compute_content_hash(text: str) -> str:
    """Compute SHA-256 content hash for incremental indexing."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def scan_repository(root: Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> ScanResult:
    """Scan repository respecting IGNORED_DIRECTORIES and .gitignore, computing content hashes."""
    if not root.is_dir():
        return ScanResult(root=root, files=(), skipped_files=0, ignored_patterns=())

    git_patterns = parse_gitignore(root)
    scanned_files: list[ScannedFile] = []
    skipped = 0

    for path in sorted(root.rglob("*")):
        if path.name == ".gitignore":
            continue
        if is_ignored(path, root):
            skipped += 1
            continue
        if not path.is_file() or path.is_symlink():
            continue

        try:
            rel_path = path.relative_to(root).as_posix()
        except ValueError:
            skipped += 1
            continue

        if matches_custom_ignore(rel_path, git_patterns):
            skipped += 1
            continue

        if path.suffix.lower() not in LANGUAGES_BY_SUFFIX:
            continue

        try:
            size = path.stat().st_size
        except OSError:
            skipped += 1
            continue

        if size > max_file_bytes:
            skipped += 1
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            skipped += 1
            continue

        c_hash = compute_content_hash(text)
        lang = LANGUAGES_BY_SUFFIX.get(path.suffix.lower())
        lines = count_lines(text)

        scanned_files.append(
            ScannedFile(
                path=rel_path,
                language=lang,
                size_bytes=size,
                lines=lines,
                content_hash=c_hash,
                content=text,
            )
        )

    return ScanResult(
        root=root,
        files=tuple(scanned_files),
        skipped_files=skipped,
        ignored_patterns=tuple(git_patterns),
    )
