"""Deterministic symbol extraction for Python and JavaScript/TypeScript with incremental indexing and graceful error handling."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Symbol:
    """Represents an extracted code symbol (function, class, method, import)."""

    name: str
    kind: str  # "function", "class", "method", "import"
    file: str
    start_line: int
    end_line: int
    signature: str | None = None
    docstring: str | None = None
    parent: str | None = None


def extract_python_symbols(file_path: str, code: str) -> list[Symbol]:
    """Extract functions, classes, methods, and imports from Python source code using AST.

    Gracefully handles SyntaxError and other parsing failures.
    """
    symbols: list[Symbol] = []
    try:
        tree = ast.parse(code, filename=file_path)
    except (SyntaxError, ValueError, TypeError):
        return symbols

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parent_name = getattr(node, "_parent_class", None)
            kind = "method" if parent_name else "function"
            
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            
            sig = _format_python_signature(node)
            doc = ast.get_docstring(node)
            
            symbols.append(
                Symbol(
                    name=node.name,
                    kind=kind,
                    file=file_path,
                    start_line=start,
                    end_line=end,
                    signature=sig,
                    docstring=doc,
                    parent=parent_name,
                )
            )

        elif isinstance(node, ast.ClassDef):
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            doc = ast.get_docstring(node)
            
            symbols.append(
                Symbol(
                    name=node.name,
                    kind="class",
                    file=file_path,
                    start_line=start,
                    end_line=end,
                    signature=f"class {node.name}",
                    docstring=doc,
                    parent=None,
                )
            )
            
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    child._parent_class = node.name

        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            sig = _format_python_import(node)
            for alias in node.names:
                symbols.append(
                    Symbol(
                        name=alias.asname or alias.name,
                        kind="import",
                        file=file_path,
                        start_line=start,
                        end_line=end,
                        signature=sig,
                    )
                )

    return symbols


def _format_python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args) if hasattr(ast, "unparse") else "..."
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        return f"{prefix} {node.name}({args}){returns}"
    except Exception:
        return f"def {node.name}(...)"


def _format_python_import(node: ast.Import | ast.ImportFrom) -> str:
    try:
        if hasattr(ast, "unparse"):
            return ast.unparse(node)
    except Exception:
        pass
    if isinstance(node, ast.Import):
        return "import " + ", ".join(alias.name for alias in node.names)
    else:
        mod = node.module or ""
        names = ", ".join(alias.name for alias in node.names)
        return f"from {mod} import {names}"


# JavaScript/TypeScript regex patterns
JS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([a-zA-Z0-9_$]+)\s*\(([^)]*)\)",
    re.MULTILINE,
)
JS_CONST_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([a-zA-Z0-9_$]+)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[a-zA-Z0-9_$]+)\s*=>",
    re.MULTILINE,
)
JS_CLASS_RE = re.compile(
    r"^\s*(?:export\s+)?(?:class|interface|type)\s+([a-zA-Z0-9_$]+)",
    re.MULTILINE,
)
JS_METHOD_RE = re.compile(
    r"^\s*(?:async\s+)?([a-zA-Z0-9_$]+)\s*\(([^)]*)\)\s*(?:\{|:\s*[^{]+)",
    re.MULTILINE,
)
JS_IMPORT_RE = re.compile(
    r"^\s*import\s+(?:[\w*\s{},]+from\s+)?['\"].*?['\"]",
    re.MULTILINE,
)


def extract_js_ts_symbols(file_path: str, code: str) -> list[Symbol]:
    """Extract functions, classes, methods, and imports from JavaScript/TypeScript code."""
    symbols: list[Symbol] = []
    lines = code.splitlines()

    current_class: str | None = None
    class_brace_depth = 0
    brace_depth = 0

    for idx, line in enumerate(lines):
        line_num = idx + 1
        stripped = line.strip()

        # Class detection
        class_match = JS_CLASS_RE.match(line)
        if class_match:
            c_name = class_match.group(1)
            current_class = c_name
            class_brace_depth = brace_depth
            symbols.append(
                Symbol(
                    name=c_name,
                    kind="class",
                    file=file_path,
                    start_line=line_num,
                    end_line=line_num,
                    signature=stripped,
                )
            )

        # Function definition
        func_match = JS_FUNC_RE.match(line)
        if func_match:
            f_name = func_match.group(1)
            kind = "method" if current_class else "function"
            symbols.append(
                Symbol(
                    name=f_name,
                    kind=kind,
                    file=file_path,
                    start_line=line_num,
                    end_line=line_num,
                    signature=stripped,
                    parent=current_class,
                )
            )

        # Arrow function constant
        arrow_match = JS_CONST_ARROW_RE.match(line)
        if arrow_match:
            f_name = arrow_match.group(1)
            symbols.append(
                Symbol(
                    name=f_name,
                    kind="function",
                    file=file_path,
                    start_line=line_num,
                    end_line=line_num,
                    signature=stripped,
                )
            )

        # Method definition
        method_match = JS_METHOD_RE.match(line)
        if method_match and not class_match and not func_match:
            m_name = method_match.group(1)
            if m_name not in ("if", "for", "while", "switch", "catch", "function", "return"):
                kind = "method" if current_class else "function"
                symbols.append(
                    Symbol(
                        name=m_name,
                        kind=kind,
                        file=file_path,
                        start_line=line_num,
                        end_line=line_num,
                        signature=stripped,
                        parent=current_class,
                    )
                )

        # Imports
        if JS_IMPORT_RE.match(line):
            symbols.append(
                Symbol(
                    name="import",
                    kind="import",
                    file=file_path,
                    start_line=line_num,
                    end_line=line_num,
                    signature=stripped,
                )
            )

        # Brace tracking
        if "{" in line:
            brace_depth += line.count("{")
        if "}" in line:
            brace_depth -= line.count("}")
            if current_class and brace_depth <= class_brace_depth:
                current_class = None

    return symbols


def extract_symbols(file_path: str, language: str | None, code: str) -> list[Symbol]:
    """Dispatch symbol extraction based on language."""
    if not language:
        if file_path.endswith((".py", ".pyi")):
            language = "Python"
        elif file_path.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")):
            language = "TypeScript" if "ts" in file_path else "JavaScript"

    if language == "Python":
        return extract_python_symbols(file_path, code)
    elif language in ("JavaScript", "TypeScript"):
        return extract_js_ts_symbols(file_path, code)
    return []


@dataclass
class SymbolIndex:
    """Incremental symbol index keyed by file path and content hash."""

    _cache: dict[tuple[str, str], tuple[Symbol, ...]] = field(default_factory=dict)

    def get_or_extract(self, file_path: str, language: str | None, code: str, content_hash: str) -> tuple[Symbol, ...]:
        key = (file_path, content_hash)
        if key in self._cache:
            return self._cache[key]
        
        symbols = tuple(extract_symbols(file_path, language, code))
        self._cache[key] = symbols
        return symbols

    def invalidate(self, file_path: str) -> None:
        keys_to_remove = [k for k in self._cache if k[0] == file_path]
        for k in keys_to_remove:
            del self._cache[k]
