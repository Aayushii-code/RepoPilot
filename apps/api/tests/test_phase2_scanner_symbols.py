"""Comprehensive unit tests for Phase 2.1: Repository Scanner and Symbol Intelligence."""

from __future__ import annotations

from pathlib import Path
import pytest

from repopilot.analysis import (
    SymbolIndex,
    compute_content_hash,
    extract_js_ts_symbols,
    extract_python_symbols,
    extract_symbols,
    parse_gitignore,
    scan_repository,
)


def test_compute_content_hash() -> None:
    h1 = compute_content_hash("def foo(): pass")
    h2 = compute_content_hash("def foo(): pass")
    h3 = compute_content_hash("def bar(): pass")

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64  # SHA-256 hex digest length


def test_parse_gitignore(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("*.log\n# comment\nbuild/\n\ntemp_file.txt\n", encoding="utf-8")

    patterns = parse_gitignore(tmp_path)
    assert "*.log" in patterns
    assert "build/" in patterns
    assert "temp_file.txt" in patterns
    assert "# comment" not in patterns


def test_scan_repository_with_ignores(tmp_path: Path) -> None:
    # Create source files and ignored directories/files
    (tmp_path / "src").mkdir()
    (tmp_path / "build").mkdir()
    (tmp_path / ".gitignore").write_text("dist/\n*.tmp\n", encoding="utf-8")

    py_file = tmp_path / "src" / "main.py"
    py_file.write_text("def main():\n    print('hello')\n", encoding="utf-8")

    ignored_file = tmp_path / "build" / "out.py"
    ignored_file.write_text("print('ignored')", encoding="utf-8")

    tmp_file = tmp_path / "src" / "test.tmp"
    tmp_file.write_text("ignored tmp", encoding="utf-8")

    result = scan_repository(tmp_path)
    paths = [f.path for f in result.files]

    assert "src/main.py" in paths
    assert "build/out.py" not in paths
    assert "src/test.tmp" not in paths
    assert len(result.files) == 1
    assert result.files[0].content_hash is not None
    assert result.files[0].lines == 2


def test_python_symbol_extraction() -> None:
    code = '''
import os
from pathlib import Path

class MyClass:
    """A sample class."""
    def __init__(self, name: str):
        self.name = name

    def greet(self) -> str:
        return f"Hello {self.name}"

def standalone_func(x: int) -> int:
    return x * 2
'''
    symbols = extract_python_symbols("test.py", code)
    
    names = {s.name for s in symbols}
    assert "MyClass" in names
    assert "__init__" in names
    assert "greet" in names
    assert "standalone_func" in names
    assert "os" in names
    assert "Path" in names

    # Check method parent and signature
    greet_sym = next(s for s in symbols if s.name == "greet")
    assert greet_sym.parent == "MyClass"
    assert greet_sym.kind == "method"
    assert greet_sym.signature is not None

    class_sym = next(s for s in symbols if s.name == "MyClass")
    assert class_sym.kind == "class"
    assert class_sym.docstring == "A sample class."


def test_python_symbol_malformed_code() -> None:
    malformed = "def broken_func( : invalid syntax"
    symbols = extract_python_symbols("broken.py", malformed)
    assert symbols == []  # Graceful handling without crashing


def test_js_ts_symbol_extraction() -> None:
    code = '''
import { useState } from 'react';

export function calculateTotal(a, b) {
    return a + b;
}

export const arrowFunc = (x) => {
    return x * 2;
};

export class UserProfile {
    constructor(username) {
        this.username = username;
    }

    render() {
        return this.username;
    }
}
'''
    symbols = extract_js_ts_symbols("component.tsx", code)
    names = {s.name for s in symbols}

    assert "calculateTotal" in names
    assert "arrowFunc" in names
    assert "UserProfile" in names
    assert "render" in names
    assert "import" in names

    render_sym = next(s for s in symbols if s.name == "render")
    assert render_sym.parent == "UserProfile"
    assert render_sym.kind == "method"


def test_js_ts_malformed_code() -> None:
    code = "export function {{{ invalid syntax"
    symbols = extract_js_ts_symbols("bad.js", code)
    # Should handle gracefully (empty or partial without throwing exception)
    assert isinstance(symbols, list)


def test_symbol_index_incremental() -> None:
    index = SymbolIndex()
    code1 = "def foo(): pass"
    hash1 = compute_content_hash(code1)

    syms1 = index.get_or_extract("foo.py", "Python", code1, hash1)
    assert len(syms1) == 1
    assert syms1[0].name == "foo"

    # Call again with same hash -> cache hit
    syms2 = index.get_or_extract("foo.py", "Python", code1, hash1)
    assert syms1 is syms2

    # Invalidate or change hash
    code2 = "def bar(): pass"
    hash2 = compute_content_hash(code2)
    syms3 = index.get_or_extract("foo.py", "Python", code2, hash2)
    assert len(syms3) == 1
    assert syms3[0].name == "bar"
