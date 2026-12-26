"""Regression tests for the five Phase-1 bug fixes."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from repopilot.agent.implement import MAX_SOURCE_CHARS, UnsafePathError, resolve_write_target
from repopilot.analysis.profile import build_profile, is_ignored
from repopilot.config import Settings
from repopilot.execution.environment import ShellSandbox, build_execution_environment
from repopilot.execution.steps import DiagnoseFailuresStep


# ------------------------------------------------------------------ bug 1 ignore rules


class TestIgnoreRules:
    def _repo(self, tmp_path: Path) -> Path:
        root = tmp_path / "repo"
        (root / "src").mkdir(parents=True)
        (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
        (root / ".venv" / "lib").mkdir(parents=True)
        (root / ".venv" / "lib" / "x.py").write_text("y = 2\n", encoding="utf-8")
        (root / "node_modules" / "pkg").mkdir(parents=True)
        (root / "node_modules" / "pkg" / "y.js").write_text("z = 3\n", encoding="utf-8")
        (root / "a" / "b" / "node_modules").mkdir(parents=True)
        (root / "a" / "b" / "node_modules" / "deep.js").write_text("d = 4\n", encoding="utf-8")
        (root / ".tox").write_text("ignored top-level file\n", encoding="utf-8")
        (root / "dist").mkdir()
        (root / "dist" / "bundle.js").write_text("b = 5\n", encoding="utf-8")
        return root

    def test_ignored_top_level_file_is_excluded(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        target = root / ".tox"

        assert is_ignored(target, root) is True

    def test_ignored_nested_file_is_excluded(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        target = root / "node_modules" / "pkg" / "y.js"

        assert is_ignored(target, root) is True

    def test_ignored_directory_is_excluded(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        target = root / ".venv" / "lib" / "x.py"

        assert is_ignored(target, root) is True

    def test_deeply_nested_ignored_directory_is_excluded(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        target = root / "a" / "b" / "node_modules" / "deep.js"

        assert is_ignored(target, root) is True

    def test_non_ignored_file_is_indexed(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        profile = build_profile(root)

        paths = [f.path for f in profile.files]
        assert "src/app.py" in paths
        assert not any(".venv" in p for p in paths)
        assert not any("node_modules" in p for p in paths)
        assert not any("dist" in p for p in paths)
        assert not any(".tox" in p for p in paths)


# ------------------------------------------------------------------ bug 2 docker defaults


class TestExecutionEnvironmentDefaults:
    def _settings(self, tmp_path: Path, **overrides: Any) -> Settings:
        base = dict(
            _env_file=None,
            workspace_dir=tmp_path / "ws",
            execution_backend="local",
            sandbox_docker_binary="docker",
            test_timeout_seconds=30.0,
        )
        base.update(overrides)
        return Settings(**base)

    def test_local_backend_unchanged(self, tmp_path: Path) -> None:
        settings = self._settings(tmp_path)
        env = build_execution_environment(settings)

        assert isinstance(env, ShellSandbox)
        assert env.default_timeout == 30.0

    def test_docker_explicit_scope_is_used(self, tmp_path: Path) -> None:
        scope = tmp_path / "run" / "checkout"
        settings = self._settings(tmp_path, execution_backend="docker")
        env = build_execution_environment(settings, scope=scope)

        assert env.workspace_root == scope.resolve()

    def test_docker_default_scope_resolves_safely(self, tmp_path: Path) -> None:
        settings = self._settings(tmp_path, execution_backend="docker")
        env = build_execution_environment(settings)

        assert env.workspace_root == (tmp_path / "ws").resolve()

    def test_explicit_scope_overrides_default(self, tmp_path: Path) -> None:
        scope = tmp_path / "elsewhere"
        settings = self._settings(tmp_path, execution_backend="docker")
        env = build_execution_environment(settings, scope=scope)

        assert env.workspace_root == scope.resolve()


# ------------------------------------------------------------------ bug 3 path validation


class TestResolveWriteTargetRegression:
    @pytest.mark.parametrize(
        "path",
        [
            "\\\\server\\share\\file.py",
            "//server/share/file.py",
            "/etc/passwd",
            "C:\\Windows\\system32\\hosts",
            "c:/temp/x",
        ],
    )
    def test_refuses_absolute_and_unc_paths(self, tmp_path: Path, path: str) -> None:
        with pytest.raises(UnsafePathError):
            resolve_write_target(tmp_path, path)

    @pytest.mark.parametrize(
        "path", ["../outside.py", "src/../../outside.py", "src\\..\\..\\outside.py"]
    )
    def test_refuses_traversal_in_every_form(self, tmp_path: Path, path: str) -> None:
        with pytest.raises(UnsafePathError, match="leaves the workspace"):
            resolve_write_target(tmp_path, path)

    def test_refuses_a_symlink_escape(self, tmp_path: Path) -> None:
        outside = tmp_path.parent / "outside_target"
        outside.mkdir(exist_ok=True)
        (outside / "loot.txt").write_text("not yours\n", encoding="utf-8")
        root = tmp_path / "checkout"
        root.mkdir()
        try:
            (root / "link").symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks are not available here")

        with pytest.raises(UnsafePathError, match="outside the workspace"):
            resolve_write_target(root, "link/loot.txt")

    def test_valid_nested_project_path_remains_writable(self, tmp_path: Path) -> None:
        target = resolve_write_target(tmp_path, "src/widgets/core.py")

        assert target == (tmp_path / "src" / "widgets" / "core.py").resolve()


# ------------------------------------------------------------------ bug 5 repair tracking


class FakeStepContext:
    def __init__(self, state: dict[str, Any], local: Path) -> None:
        self.state = state
        self._local = local

    def local_path(self) -> Path:
        return self._local


class TestRepairableRegression:
    def _step(self) -> DiagnoseFailuresStep:
        return DiagnoseFailuresStep()

    def test_duplicate_written_paths_are_deduplicated(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        state = {"written": [{"path": "a.py"}, {"path": "a.py"}]}
        ctx = FakeStepContext(state, tmp_path)
        result = self._step()._repairable(ctx)

        assert len(result) == 1
        assert result[0][0] == "a.py"
        assert result[0][1] == "x = 1\n"

    def test_backslash_variant_of_the_same_path_is_deduplicated(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        state = {"written": [{"path": "a.py"}, {"path": "./a.py"}]}
        ctx = FakeStepContext(state, tmp_path)
        result = self._step()._repairable(ctx)

        assert len(result) == 1

    def test_missing_metadata_is_skipped_gracefully(self, tmp_path: Path) -> None:
        state = {"written": [{}, {"path": 123}, {"path": "   "}]}
        ctx = FakeStepContext(state, tmp_path)
        result = self._step()._repairable(ctx)

        assert result == []

    def test_non_dict_entries_are_skipped(self, tmp_path: Path) -> None:
        state = {"written": ["not-a-dict", {"path": "a.py"}]}
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        ctx = FakeStepContext(state, tmp_path)
        result = self._step()._repairable(ctx)

        assert [path for path, _ in result] == ["a.py"]

    def test_unreadable_file_reports_none_not_an_error(self, tmp_path: Path) -> None:
        state = {"written": [{"path": "missing.py"}]}
        ctx = FakeStepContext(state, tmp_path)
        result = self._step()._repairable(ctx)

        assert result == [("missing.py", None)]
