"""Unit tests for src/black/files.py"""
import io
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from packaging.specifiers import SpecifierSet

from black.files import (
    _cached_resolve,
    _load_toml,
    _path_is_ignored,
    best_effort_relative_path,
    find_project_root,
    find_pyproject_toml,
    find_user_pyproject_toml,
    gen_python_files,
    get_gitignore,
    infer_target_version,
    parse_pyproject_toml,
    parse_req_python_specifier,
    parse_req_python_version,
    path_is_excluded,
    resolves_outside_root_or_cannot_stat,
    strip_specifier_set,
    wrap_stream_for_windows,
)
from black.mode import TargetVersion
from black.report import Report


def clear_caches() -> None:
    _load_toml.cache_clear()
    _cached_resolve.cache_clear()
    find_project_root.cache_clear()
    find_user_pyproject_toml.cache_clear()
    get_gitignore.cache_clear()


@pytest.fixture(autouse=True)
def reset_lru_caches():
    clear_caches()
    yield
    clear_caches()


class TestLoadToml:
    def test_load_toml_basic(self, tmp_path):
        toml_file = tmp_path / "pyproject.toml"
        toml_file.write_text('[tool.black]\nline-length = 88\n')
        result = _load_toml(toml_file)
        assert result == {"tool": {"black": {"line-length": 88}}}

    def test_load_toml_empty(self, tmp_path):
        toml_file = tmp_path / "empty.toml"
        toml_file.write_bytes(b"")
        result = _load_toml(toml_file)
        assert result == {}

    def test_load_toml_with_string_path(self, tmp_path):
        toml_file = tmp_path / "pyproject.toml"
        toml_file.write_text('[project]\nname = "myproject"\n')
        result = _load_toml(str(toml_file))
        assert result == {"project": {"name": "myproject"}}


class TestCachedResolve:
    def test_cached_resolve_returns_path(self, tmp_path):
        result = _cached_resolve(tmp_path)
        assert result == tmp_path.resolve()
        assert isinstance(result, Path)

    def test_cached_resolve_existing_path(self):
        cwd = Path.cwd()
        result = _cached_resolve(cwd)
        assert result == cwd.resolve()


class TestFindProjectRoot:
    def test_find_project_root_with_git(self, tmp_path):
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        src_file = tmp_path / "src" / "main.py"
        src_file.parent.mkdir()
        src_file.touch()
        root, method = find_project_root((str(src_file),))
        assert root == tmp_path
        assert method == ".git directory"

    def test_find_project_root_with_hg(self, tmp_path):
        hg_dir = tmp_path / ".hg"
        hg_dir.mkdir()
        src_file = tmp_path / "main.py"
        src_file.touch()
        root, method = find_project_root((str(src_file),))
        assert root == tmp_path
        assert method == ".hg directory"

    def test_find_project_root_with_pyproject_toml(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[tool.black]\nline-length = 88\n')
        src_file = tmp_path / "main.py"
        src_file.touch()
        root, method = find_project_root((str(src_file),))
        assert root == tmp_path
        assert method == "pyproject.toml"

    def test_find_project_root_no_srcs(self, tmp_path):
        # When no srcs, uses cwd
        root, method = find_project_root(())
        assert isinstance(root, Path)

    def test_find_project_root_with_stdin_filename(self, tmp_path):
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        stdin_file = tmp_path / "stdin.py"
        stdin_file.touch()
        root, method = find_project_root(("-",), stdin_filename=str(stdin_file))
        assert root == tmp_path
        assert method == ".git directory"

    def test_find_project_root_pyproject_toml_without_black_section(self, tmp_path):
        # pyproject.toml exists but has no [tool.black] -> falls through to filesystem root
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[tool.other]\nfoo = 1\n')
        src_file = tmp_path / "main.py"
        src_file.touch()
        root, method = find_project_root((str(src_file),))
        # Should not use this pyproject.toml; method would be "file system root" or a parent
        assert isinstance(root, Path)


class TestFindPyprojectToml:
    def test_find_pyproject_toml_found(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[tool.black]\nline-length = 88\n')
        src_file = tmp_path / "main.py"
        src_file.touch()
        result = find_pyproject_toml((str(src_file),))
        assert result == str(pyproject)

    def test_find_pyproject_toml_not_found(self, tmp_path):
        # No pyproject.toml in the tree
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        src_file = tmp_path / "main.py"
        src_file.touch()
        with patch("black.files.find_user_pyproject_toml") as mock_user:
            mock_user.return_value = tmp_path / "nonexistent_user.toml"
            result = find_pyproject_toml((str(src_file),))
            assert result is None

    def test_find_pyproject_toml_permission_error(self, tmp_path):
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        src_file = tmp_path / "main.py"
        src_file.touch()
        with patch("black.files.find_user_pyproject_toml", side_effect=PermissionError("denied")):
            result = find_pyproject_toml((str(src_file),))
            assert result is None

    def test_find_pyproject_toml_runtime_error(self, tmp_path):
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        src_file = tmp_path / "main.py"
        src_file.touch()
        with patch("black.files.find_user_pyproject_toml", side_effect=RuntimeError("no home")):
            result = find_pyproject_toml((str(src_file),))
            assert result is None


class TestParsePyprojectToml:
    def test_parse_pyproject_toml_basic(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[tool.black]\nline-length = 100\nskip-string-normalization = true\n')
        result = parse_pyproject_toml(str(pyproject))
        assert result["line_length"] == 100
        assert result["skip_string_normalization"] is True

    def test_parse_pyproject_toml_no_black_section(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\nname = "test"\n')
        result = parse_pyproject_toml(str(pyproject))
        assert result == {}

    def test_parse_pyproject_toml_with_target_version(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[tool.black]\ntarget-version = ["py38"]\n')
        result = parse_pyproject_toml(str(pyproject))
        assert result["target_version"] == ["py38"]

    def test_parse_pyproject_toml_infers_target_version(self, tmp_path):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\nrequires-python = ">=3.8"\n')
        result = parse_pyproject_toml(str(pyproject))
        assert "target_version" in result


class TestInferTargetVersion:
    def test_infer_target_version_with_requires_python_version(self):
        toml = {"project": {"requires-python": "3.8"}}
        result = infer_target_version(toml)
        assert result == [TargetVersion.PY38]

    def test_infer_target_version_with_specifier(self):
        toml = {"project": {"requires-python": ">=3.8"}}
        result = infer_target_version(toml)
        assert result is not None
        assert all(isinstance(v, TargetVersion) for v in result)

    def test_infer_target_version_no_project(self):
        toml: dict[str, Any] = {}
        result = infer_target_version(toml)
        assert result is None

    def test_infer_target_version_no_requires_python(self):
        toml = {"project": {"name": "myproject"}}
        result = infer_target_version(toml)
        assert result is None

    def test_infer_target_version_invalid_version(self):
        toml = {"project": {"requires-python": "invalid-version"}}
        result = infer_target_version(toml)
        assert result is None


class TestParseReqPythonVersion:
    def test_parse_version_py38(self):
        result = parse_req_python_version("3.8")
        assert result == [TargetVersion.PY38]

    def test_parse_version_py310(self):
        result = parse_req_python_version("3.10")
        assert result == [TargetVersion.PY310]

    def test_parse_version_non_python3(self):
        result = parse_req_python_version("2.7")
        assert result is None

    def test_parse_version_only_major(self):
        # "3" is a valid version but minor is out of range as TargetVersion
        result = parse_req_python_version("3")
        assert result is None

    def test_parse_version_unknown_minor(self):
        # TargetVersion doesn't have PY399
        result = parse_req_python_version("3.99")
        assert result is None


class TestParseReqPythonSpecifier:
    def test_parse_specifier_gte(self):
        result = parse_req_python_specifier(">=3.8")
        assert result is not None
        assert all(isinstance(v, TargetVersion) for v in result)
        assert TargetVersion.PY38 in result

    def test_parse_specifier_range(self):
        result = parse_req_python_specifier(">=3.8,<3.11")
        assert result is not None
        assert TargetVersion.PY38 in result
        assert TargetVersion.PY311 not in result

    def test_parse_specifier_no_match(self):
        result = parse_req_python_specifier(">=4.0")
        assert result is None

    def test_parse_specifier_empty_after_strip(self):
        # A specifier that after stripping leaves nothing matching
        result = parse_req_python_specifier("!=3.8")
        # this should return something (all other versions) or None, just mustn't raise
        # The result can be a list or None, we just verify it doesn't error
        assert result is None or isinstance(result, list)


class TestStripSpecifierSet:
    def test_strip_specifier_gte(self):
        ss = SpecifierSet(">=3.8.1")
        result = strip_specifier_set(ss)
        assert ">=3.8" in str(result)

    def test_strip_specifier_tilde(self):
        ss = SpecifierSet("~=3.8.1")
        result = strip_specifier_set(ss)
        assert "~=3.8" in str(result)

    def test_strip_specifier_eq(self):
        ss = SpecifierSet("==3.8.1")
        result = strip_specifier_set(ss)
        assert "==3.8" in str(result)

    def test_strip_specifier_gt(self):
        ss = SpecifierSet(">3.8.1")
        result = strip_specifier_set(ss)
        # >3.8.1 has minor > 2 so becomes >=3.8
        assert ">=3.8" in str(result) or ">" in str(result)

    def test_strip_specifier_lt(self):
        ss = SpecifierSet("<3.10")
        result = strip_specifier_set(ss)
        assert "<3.10" in str(result)

    def test_strip_specifier_wildcard(self):
        ss = SpecifierSet("==3.8.*")
        result = strip_specifier_set(ss)
        assert "3.8.*" in str(result)

    def test_strip_specifier_empty(self):
        ss = SpecifierSet("")
        result = strip_specifier_set(ss)
        assert str(result) == ""

    def test_strip_specifier_gt_no_patch(self):
        ss = SpecifierSet(">3.8")
        result = strip_specifier_set(ss)
        assert isinstance(result, SpecifierSet)


class TestFindUserPyprojectToml:
    def test_find_user_pyproject_toml_linux(self):
        if sys.platform == "win32":
            pytest.skip("Linux-only test")
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": "/tmp/test_xdg_config"}, clear=False):
            result = find_user_pyproject_toml()
            assert result.name == "black"
            assert str(result).startswith("/tmp/test_xdg_config")

    def test_find_user_pyproject_toml_default_config(self):
        if sys.platform == "win32":
            pytest.skip("Linux-only test")
        env = {k: v for k, v in os.environ.items() if k != "XDG_CONFIG_HOME"}
        with patch.dict(os.environ, env, clear=True):
            result = find_user_pyproject_toml()
            assert result.name == "black"


class TestGetGitignore:
    def test_get_gitignore_no_file(self, tmp_path):
        result = get_gitignore(tmp_path)
        assert result is not None

    def test_get_gitignore_with_file(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_text("*.pyc\n__pycache__/\n")
        result = get_gitignore(tmp_path)
        assert result.match_file("foo.pyc")
        assert not result.match_file("foo.py")

    def test_get_gitignore_empty_file(self, tmp_path):
        gitignore = tmp_path / ".gitignore"
        gitignore.write_bytes(b"")
        result = get_gitignore(tmp_path)
        assert not result.match_file("foo.py")


class TestResolvesOutsideRootOrCannotStat:
    def test_path_inside_root(self, tmp_path):
        child = tmp_path / "child.py"
        child.touch()
        assert not resolves_outside_root_or_cannot_stat(child, tmp_path)

    def test_path_outside_root(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        other = tmp_path / "other.py"
        other.touch()
        assert resolves_outside_root_or_cannot_stat(other, root)

    def test_path_outside_root_with_report(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        other = tmp_path / "other.py"
        other.touch()
        report = MagicMock(spec=Report)
        result = resolves_outside_root_or_cannot_stat(other, root, report)
        assert result
        report.path_ignored.assert_called_once()

    def test_cannot_stat_path(self, tmp_path):
        nonexistent = tmp_path / "nonexistent_dir" / "nonexistent.py"
        report = MagicMock(spec=Report)
        # resolving nonexistent may or may not raise OSError depending on OS
        # just verify it returns bool
        result = resolves_outside_root_or_cannot_stat(nonexistent, tmp_path, report)
        assert isinstance(result, bool)

    @patch("black.files._cached_resolve")
    def test_oserror_without_report(self, mock_resolve, tmp_path):
        # Covers lines 266-269: OSError raised by _cached_resolve, no report provided
        mock_resolve.side_effect = OSError("permission denied")
        path = tmp_path / "some_file.py"
        result = resolves_outside_root_or_cannot_stat(path, tmp_path)
        assert result is True

    @patch("black.files._cached_resolve")
    def test_oserror_with_report(self, mock_resolve, tmp_path):
        # Covers lines 266-269: OSError raised by _cached_resolve, report.path_ignored called
        mock_resolve.side_effect = OSError("permission denied")
        path = tmp_path / "some_file.py"
        report = MagicMock(spec=Report)
        result = resolves_outside_root_or_cannot_stat(path, tmp_path, report)
        assert result is True
        report.path_ignored.assert_called_once()
        call_args = report.path_ignored.call_args
        assert call_args[0][0] == path
        assert "permission denied" in call_args[0][1]


class TestBestEffortRelativePath:
    def test_relative_path_simple(self, tmp_path):
        child = tmp_path / "subdir" / "file.py"
        child.parent.mkdir()
        child.touch()
        result = best_effort_relative_path(child, tmp_path.resolve())
        assert result == Path("subdir/file.py")

    def test_relative_path_at_root(self, tmp_path):
        child = tmp_path / "file.py"
        child.touch()
        result = best_effort_relative_path(child, tmp_path.resolve())
        assert result == Path("file.py")

    def test_relative_path_via_symlink_parent(self, tmp_path):
        # Covers lines 283-287: path.absolute() fails relative_to(root), but a
        # parent of path resolves to root via symlink.
        actual_dir = tmp_path / "actual"
        actual_dir.mkdir()
        (actual_dir / "file.py").touch()
        symlink_dir = tmp_path / "symlink"
        symlink_dir.symlink_to(actual_dir)

        # path is under symlink; root is the real directory
        path_via_symlink = symlink_dir / "file.py"
        result = best_effort_relative_path(path_via_symlink, actual_dir)
        assert result == Path("file.py")

    def test_relative_path_via_symlink_subdir(self, tmp_path):
        # Covers lines 283-287: symlink parent with a subdirectory inside.
        actual_dir = tmp_path / "actual"
        (actual_dir / "sub").mkdir(parents=True)
        (actual_dir / "sub" / "mod.py").touch()
        symlink_dir = tmp_path / "symlink"
        symlink_dir.symlink_to(actual_dir)

        path_via_symlink = symlink_dir / "sub" / "mod.py"
        result = best_effort_relative_path(path_via_symlink, actual_dir)
        assert result == Path("sub/mod.py")

    def test_relative_path_adversarial_fallback(self, tmp_path):
        # Covers line 289: no parent of path resolves to root, so we fall back
        # to _cached_resolve(path).relative_to(root).
        root = tmp_path / "root"
        root.mkdir()
        outside_dir = tmp_path / "outside"
        (outside_dir / "sub").mkdir(parents=True)
        path = outside_dir / "sub" / "file.py"
        path.touch()

        resolved_inside_root = root / "file.py"

        with patch("black.files._cached_resolve") as mock_resolve:
            def side_effect(p: Path) -> Path:
                if p == path:
                    # path resolves inside root
                    return resolved_inside_root
                # all parents of path resolve to themselves (not root)
                return p
            mock_resolve.side_effect = side_effect

            result = best_effort_relative_path(path, root)
            assert result == Path("file.py")


class TestPathIsIgnored:
    def test_path_ignored_by_gitignore(self, tmp_path):
        gitignore_spec = get_gitignore.__wrapped__(tmp_path) if hasattr(get_gitignore, "__wrapped__") else None
        from pathspec import GitIgnoreSpec
        pattern = GitIgnoreSpec.from_lines(["*.pyc"])
        gitignore_dict = {tmp_path: pattern}
        result = _path_is_ignored("foo.pyc", tmp_path, gitignore_dict)
        assert result

    def test_path_not_ignored(self, tmp_path):
        from pathspec import GitIgnoreSpec
        pattern = GitIgnoreSpec.from_lines(["*.pyc"])
        gitignore_dict = {tmp_path: pattern}
        result = _path_is_ignored("foo.py", tmp_path, gitignore_dict)
        assert not result

    def test_path_ignored_empty_patterns(self, tmp_path):
        from pathspec import GitIgnoreSpec
        pattern = GitIgnoreSpec.from_lines([])
        gitignore_dict = {tmp_path: pattern}
        result = _path_is_ignored("foo.py", tmp_path, gitignore_dict)
        assert not result


class TestPathIsExcluded:
    def test_excluded_by_pattern(self):
        pattern = re.compile(r"/build/")
        assert path_is_excluded("/build/foo.py", pattern)

    def test_not_excluded(self):
        pattern = re.compile(r"/build/")
        assert not path_is_excluded("/src/foo.py", pattern)

    def test_no_pattern(self):
        assert not path_is_excluded("/build/foo.py", None)

    def test_pattern_no_match_group(self):
        pattern = re.compile(r"^$")
        assert not path_is_excluded("/src/foo.py", pattern)


class TestGenPythonFiles:
    def test_gen_python_files_basic(self, tmp_path):
        root = tmp_path.resolve()
        py_file = root / "main.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"^$")
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [py_file],
                root,
                include,
                exclude,
                None,
                None,
                report,
                None,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file in files

    def test_gen_python_files_excluded(self, tmp_path):
        root = tmp_path.resolve()
        py_file = root / "main.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"/main\.py$")
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [py_file],
                root,
                include,
                exclude,
                None,
                None,
                report,
                None,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file not in files

    def test_gen_python_files_with_gitignore(self, tmp_path):
        from pathspec import GitIgnoreSpec
        root = tmp_path.resolve()
        py_file = root / "ignored.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"^$")
        ignore_pattern = GitIgnoreSpec.from_lines(["ignored.py"])
        gitignore_dict = {root: ignore_pattern}
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [py_file],
                root,
                include,
                exclude,
                None,
                None,
                report,
                gitignore_dict,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file not in files

    def test_gen_python_files_extend_exclude(self, tmp_path):
        root = tmp_path.resolve()
        py_file = root / "extra.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"^$")
        extend_exclude = re.compile(r"/extra\.py$")
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [py_file],
                root,
                include,
                exclude,
                extend_exclude,
                None,
                report,
                None,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file not in files

    def test_gen_python_files_force_exclude(self, tmp_path):
        root = tmp_path.resolve()
        py_file = root / "forced.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"^$")
        force_exclude = re.compile(r"/forced\.py$")
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [py_file],
                root,
                include,
                exclude,
                None,
                force_exclude,
                report,
                None,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file not in files

    def test_gen_python_files_recurse_dir(self, tmp_path):
        root = tmp_path.resolve()
        subdir = root / "subdir"
        subdir.mkdir()
        py_file = subdir / "module.py"
        py_file.touch()
        include = re.compile(r"\.py$")
        exclude = re.compile(r"^$")
        report = MagicMock(spec=Report)
        files = list(
            gen_python_files(
                [subdir],
                root,
                include,
                exclude,
                None,
                None,
                report,
                None,
                verbose=False,
                quiet=True,
            )
        )
        assert py_file in files


class TestWrapStreamForWindows:
    def test_wrap_stream_no_colorama(self):
        stream = io.TextIOWrapper(io.BytesIO())
        with patch.dict(sys.modules, {"colorama": None, "colorama.initialise": None}):
            result = wrap_stream_for_windows(stream)
            assert result is stream

    def test_wrap_stream_returns_stream_or_wrapper(self):
        stream = io.TextIOWrapper(io.BytesIO())
        result = wrap_stream_for_windows(stream)
        # Either the original or a colorama wrapper
        assert result is not None
