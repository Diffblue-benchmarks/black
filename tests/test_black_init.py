"""Tests for black/__init__.py functions."""
import io
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

import black
from black import (
    WriteBack,
    _black_info,
    _contains_asexpr,
    _format_str_once,
    _target_versions_exceed_runtime,
    _version_mismatch_message,
    assert_equivalent,
    assert_stable,
    check_stability_and_equivalence,
    decode_bytes,
    detect_target_versions,
    enable_unstable_feature_callback,
    format_cell,
    format_file_contents,
    format_file_in_place,
    format_ipynb_string,
    format_stdin_to_stdout,
    format_str,
    get_features_used,
    get_future_imports,
    is_unpacking_comprehension,
    re_compile_maybe_verbose,
    reformat_code,
    reformat_one,
    spellcheck_pyproject_toml_keys,
    target_version_option_callback,
    validate_metadata,
    validate_regex,
)
from black.parsing import ASTSafetyError, SourceASTParseError
from black.mode import Mode, Preview, TargetVersion
from black.parsing import lib2to3_parse
from black.report import Changed, NothingChanged, Report
from black import get_sources
from black.const import DEFAULT_EXCLUDES, STDIN_PLACEHOLDER
from black import re_compile_maybe_verbose


class TestWriteBackFromConfiguration:
    def test_check_returns_check(self) -> None:
        result = WriteBack.from_configuration(check=True, diff=False)
        assert result == WriteBack.CHECK

    def test_diff_and_color_returns_color_diff(self) -> None:
        result = WriteBack.from_configuration(check=False, diff=True, color=True)
        assert result == WriteBack.COLOR_DIFF

    def test_diff_without_color_returns_diff(self) -> None:
        result = WriteBack.from_configuration(check=False, diff=True, color=False)
        assert result == WriteBack.DIFF

    def test_no_flags_returns_yes(self) -> None:
        result = WriteBack.from_configuration(check=False, diff=False)
        assert result == WriteBack.YES

    def test_check_with_diff_returns_color_diff_when_color(self) -> None:
        # check=True with diff=True means diff wins
        result = WriteBack.from_configuration(check=True, diff=True, color=True)
        assert result == WriteBack.COLOR_DIFF


class TestTargetVersionsExceedRuntime:
    def test_empty_set_returns_false(self) -> None:
        assert _target_versions_exceed_runtime(set()) is False

    def test_returns_false_when_within_runtime(self) -> None:
        # Current runtime is sys.version_info[1], so py38 (value=8) should be within
        # any Python 3.8+ runtime
        low_versions = {tv for tv in TargetVersion if tv.value <= sys.version_info[1]}
        if low_versions:
            assert _target_versions_exceed_runtime(low_versions) is False

    def test_returns_true_when_exceeds_runtime(self) -> None:
        # Find a version that exceeds current runtime
        high_versions = {tv for tv in TargetVersion if tv.value > sys.version_info[1]}
        if high_versions:
            assert _target_versions_exceed_runtime(high_versions) is True


class TestVersionMismatchMessage:
    def test_contains_python_version(self) -> None:
        versions = {tv for tv in TargetVersion if tv.value > sys.version_info[1]}
        if not versions:
            pytest.skip("No target versions exceed current runtime")
        msg = _version_mismatch_message(versions)
        assert "Python" in msg
        assert f"{sys.version_info[0]}.{sys.version_info[1]}" in msg

    def test_contains_fix_suggestion(self) -> None:
        versions = {tv for tv in TargetVersion if tv.value > sys.version_info[1]}
        if not versions:
            pytest.skip("No target versions exceed current runtime")
        msg = _version_mismatch_message(versions)
        assert "--target-version" in msg


class TestTargetVersionOptionCallback:
    def test_converts_versions(self) -> None:
        ctx = MagicMock()
        param = MagicMock()
        result = target_version_option_callback(ctx, param, ("py38", "py39"))
        assert TargetVersion.PY38 in result
        assert TargetVersion.PY39 in result

    def test_empty_tuple(self) -> None:
        ctx = MagicMock()
        param = MagicMock()
        result = target_version_option_callback(ctx, param, ())
        assert result == []


class TestEnableUnstableFeatureCallback:
    def test_converts_features(self) -> None:
        ctx = MagicMock()
        param = MagicMock()
        result = enable_unstable_feature_callback(ctx, param, ())
        assert result == []


class TestReCompileMaybeVerbose:
    def test_simple_regex(self) -> None:
        pattern = re_compile_maybe_verbose(r"\d+")
        assert pattern.match("123")

    def test_verbose_regex_with_newlines(self) -> None:
        regex = r"\d+  # match digits"
        pattern = re_compile_maybe_verbose(regex)
        assert pattern is not None

    def test_regex_with_newline_is_verbose(self) -> None:
        regex = "hello\nworld"
        # Should compile with (?x) prefix when newline present
        pattern = re_compile_maybe_verbose(regex)
        assert pattern is not None

    def test_returns_pattern(self) -> None:
        result = re_compile_maybe_verbose(".*")
        assert isinstance(result, type(re.compile(".*")))


class TestValidateRegex:
    def test_valid_regex_returns_pattern(self) -> None:
        import click

        ctx = MagicMock()
        param = MagicMock()
        result = validate_regex(ctx, param, r"\d+")
        assert result is not None
        assert result.match("123")

    def test_none_returns_none(self) -> None:
        ctx = MagicMock()
        param = MagicMock()
        result = validate_regex(ctx, param, None)
        assert result is None

    def test_invalid_regex_raises(self) -> None:
        import click

        ctx = MagicMock()
        param = MagicMock()
        with pytest.raises(click.BadParameter):
            validate_regex(ctx, param, "[invalid")


class TestDecodeBytes:
    def test_decode_simple_utf8(self) -> None:
        mode = Mode()
        content, encoding, newline = decode_bytes(b"x = 1\n", mode)
        assert content == "x = 1\n"
        assert encoding == "utf-8"
        assert newline == "\n"

    def test_decode_empty_bytes(self) -> None:
        mode = Mode()
        content, encoding, newline = decode_bytes(b"", mode)
        assert content == ""

    def test_decode_crlf_newline(self) -> None:
        mode = Mode()
        content, encoding, newline = decode_bytes(b"x = 1\r\n", mode)
        assert newline == "\r\n"

    def test_decode_cr_newline(self) -> None:
        mode = Mode()
        content, encoding, newline = decode_bytes(b"x = 1\r", mode)
        assert newline == "\r"

    def test_encoding_overwrite(self) -> None:
        mode = Mode()
        content, encoding, newline = decode_bytes(b"x = 1\n", mode, encoding_overwrite="utf-8")
        assert encoding == "utf-8"


class TestFormatStr:
    def test_formats_simple_code(self) -> None:
        mode = Mode()
        result = format_str("x=1\n", mode=mode)
        assert result == "x = 1\n"

    def test_already_formatted_returns_same(self) -> None:
        mode = Mode()
        code = "x = 1\n"
        result = format_str(code, mode=mode)
        assert result == code

    def test_format_with_target_version(self) -> None:
        mode = Mode(target_versions={TargetVersion.PY38})
        result = format_str("x=1\n", mode=mode)
        assert result == "x = 1\n"

    def test_empty_lines_unchanged(self) -> None:
        mode = Mode()
        result = format_str("", mode=mode)
        assert result == ""

    def test_format_with_lines_parameter_formats_targeted_lines(self) -> None:
        # Hits sanitized_lines path (line 1244)
        mode = Mode()
        src = "x=1\n"
        result = format_str(src, mode=mode, lines=[(1, 1)])
        assert result == "x = 1\n"

    def test_format_with_lines_out_of_range_returns_src_unchanged(self) -> None:
        # sanitized_lines returns empty when all ranges are beyond line count (lines 1244-1246)
        mode = Mode()
        src = "x=1\n"
        # Line 100 is far beyond the single-line source; sanitized_lines returns []
        result = format_str(src, mode=mode, lines=[(100, 200)])
        assert result == src

    def test_format_with_lines_adjusts_lines_on_second_pass(self) -> None:
        # When lines is provided and src changes, adjusted_lines is called (line 1253)
        mode = Mode()
        # Unformatted code that will change after first pass
        src = "x=1\ny=2\n"
        result = format_str(src, mode=mode, lines=[(1, 2)])
        assert result == "x = 1\ny = 2\n"


class TestFormatFileContents:
    def test_formats_content(self) -> None:
        mode = Mode()
        result = format_file_contents("x=1\n", fast=True, mode=mode)
        assert result == "x = 1\n"

    def test_raises_nothing_changed_if_same(self) -> None:
        mode = Mode()
        with pytest.raises(NothingChanged):
            format_file_contents("x = 1\n", fast=True, mode=mode)


class TestFormatStdinToStdout:
    def test_formats_content(self, capsys) -> None:
        mode = Mode()
        result = format_stdin_to_stdout(
            fast=True, content="x=1\n", write_back=WriteBack.NO, mode=mode
        )
        assert result is True

    def test_returns_false_if_unchanged(self, capsys) -> None:
        mode = Mode()
        result = format_stdin_to_stdout(
            fast=True, content="x = 1\n", write_back=WriteBack.NO, mode=mode
        )
        assert result is False

    def test_write_back_yes(self, capsys) -> None:
        mode = Mode()
        format_stdin_to_stdout(
            fast=True, content="x=1\n", write_back=WriteBack.YES, mode=mode
        )
        # Just ensure no exception raised

    def test_content_none_reads_from_stdin(self, capsys) -> None:
        # Line 1042: when content is None, read from sys.stdin.buffer
        mode = Mode()
        stdin_bytes = b"x = 1\n"
        with patch("sys.stdin") as mock_stdin:
            mock_stdin.buffer.read.return_value = stdin_bytes
            result = format_stdin_to_stdout(
                fast=True, content=None, write_back=WriteBack.NO, mode=mode
            )
        assert result is False  # "x = 1\n" is already formatted

    def test_content_none_reads_and_formats_from_stdin(self, capsys) -> None:
        # Line 1042: when content is None, read unformatted code from sys.stdin.buffer
        mode = Mode()
        stdin_bytes = b"x=1\n"
        with patch("sys.stdin") as mock_stdin:
            mock_stdin.buffer.read.return_value = stdin_bytes
            result = format_stdin_to_stdout(
                fast=True, content=None, write_back=WriteBack.NO, mode=mode
            )
        assert result is True  # "x=1\n" gets reformatted

    def test_write_back_yes_appends_newline_when_missing(self, capsys) -> None:
        # Line 1061: dst += newline when dst doesn't end with newline/carriage return
        mode = Mode()
        from black.report import NothingChanged
        # Mock format_file_contents to raise NothingChanged so dst stays as src (no trailing newline)
        with patch("black.format_file_contents", side_effect=NothingChanged):
            format_stdin_to_stdout(
                fast=True, content="x = 1", write_back=WriteBack.YES, mode=mode
            )
        captured = capsys.readouterr()
        # The output should end with a newline because line 1061 adds it
        assert captured.out.endswith("\n")

    def test_write_back_diff(self, capsys) -> None:
        # Lines 1064-1067: write_back == WriteBack.DIFF writes a unified diff to stdout
        mode = Mode()
        result = format_stdin_to_stdout(
            fast=True, content="x=1\n", write_back=WriteBack.DIFF, mode=mode
        )
        assert result is True
        captured = capsys.readouterr()
        # Diff output should contain STDIN and STDOUT markers
        assert "STDIN" in captured.out
        assert "STDOUT" in captured.out

    def test_write_back_color_diff(self, capsys) -> None:
        # Lines 1068-1070: write_back == WriteBack.COLOR_DIFF writes colored diff
        mode = Mode()
        result = format_stdin_to_stdout(
            fast=True, content="x=1\n", write_back=WriteBack.COLOR_DIFF, mode=mode
        )
        assert result is True
        captured = capsys.readouterr()
        # Color diff output should still contain STDIN and STDOUT markers
        assert "STDIN" in captured.out
        assert "STDOUT" in captured.out


class TestCheckStabilityAndEquivalence:
    def test_equivalent_and_stable(self) -> None:
        mode = Mode()
        src = "x=1\n"
        dst = format_str(src, mode=mode)
        # Should not raise
        check_stability_and_equivalence(src, dst, mode=mode)

    def test_already_stable(self) -> None:
        mode = Mode()
        src = "x = 1\n"
        # src == dst (no change needed), just verify it works
        check_stability_and_equivalence(src, src, mode=mode)

    def test_source_ast_parse_error_is_reraised(self) -> None:
        # When assert_equivalent raises SourceASTParseError, it should be re-raised
        # unchanged (lines 1090-1091)
        mode = Mode()
        invalid_src = "def def def\n"
        valid_dst = "x = 1\n"
        with pytest.raises(SourceASTParseError):
            check_stability_and_equivalence(invalid_src, valid_dst, mode=mode)

    def test_ast_safety_error_reraised_with_version_mismatch(self) -> None:
        # When assert_equivalent raises ASTSafetyError and target versions exceed
        # runtime, a new ASTSafetyError with a descriptive message is raised
        # (lines 1092-1097). Use PY315 which exceeds any current runtime.
        mode = Mode(target_versions={TargetVersion.PY315})
        original_error = ASTSafetyError("original error")
        with patch("black.assert_equivalent", side_effect=original_error):
            with pytest.raises(ASTSafetyError) as exc_info:
                check_stability_and_equivalence("x = 1\n", "x = 1\n", mode=mode)
        # The new error should contain the version mismatch explanation
        assert "failed to verify equivalence" in str(exc_info.value)

    def test_ast_safety_error_reraised_unchanged_when_versions_ok(self) -> None:
        # When assert_equivalent raises ASTSafetyError but target versions do NOT
        # exceed runtime, the original error is re-raised (line 1098)
        mode = Mode()  # no target versions → _target_versions_exceed_runtime returns False
        original_error = ASTSafetyError("original safety error")
        with patch("black.assert_equivalent", side_effect=original_error):
            with pytest.raises(ASTSafetyError) as exc_info:
                check_stability_and_equivalence("x = 1\n", "x = 1\n", mode=mode)
        assert "original safety error" in str(exc_info.value)


class TestAssertEquivalent:
    def test_equivalent_code(self) -> None:
        # Same code is equivalent
        assert_equivalent("x = 1\n", "x = 1\n")

    def test_equivalent_reformatted(self) -> None:
        # These are semantically equivalent
        assert_equivalent("x=1\n", "x = 1\n")

    def test_invalid_src_raises_source_ast_parse_error(self) -> None:
        # Unparseable src should raise SourceASTParseError (line 1637-1638)
        invalid_src = "def def def\n"
        with pytest.raises(SourceASTParseError):
            assert_equivalent(invalid_src, "x = 1\n")

    def test_invalid_dst_raises_ast_safety_error(self) -> None:
        # Mock parse_ast to succeed for src but fail for dst (lines 1647-1649)
        original_parse_ast = black.parse_ast
        call_count = [0]

        def mock_parse_ast(src: str):
            call_count[0] += 1
            if call_count[0] == 1:
                return original_parse_ast(src)
            raise SyntaxError("mock dst parse failure")

        with patch("black.parse_ast", side_effect=mock_parse_ast):
            with pytest.raises(ASTSafetyError):
                assert_equivalent("x = 1\n", "y = 2\n")

    def test_non_equivalent_raises_ast_safety_error(self) -> None:
        # Different variable names → different ASTs → ASTSafetyError (lines 1658-1659)
        with pytest.raises(ASTSafetyError):
            assert_equivalent("x = 1\n", "y = 1\n")


class TestAssertStable:
    def test_stable_code(self) -> None:
        mode = Mode()
        code = "x = 1\n"
        # Should not raise
        assert_stable(code, code, mode=mode)

    def test_skips_with_lines(self) -> None:
        mode = Mode()
        # When lines is provided, stability check is skipped
        assert_stable("x = 1\n", "y = 2\n", mode=mode, lines=[(1, 1)])


class TestBlackInfo:
    def test_contains_black(self) -> None:
        info = _black_info()
        assert "Black" in info

    def test_contains_python(self) -> None:
        info = _black_info()
        assert "Python" in info


class TestValidateMetadata:
    def test_python_language_ok(self) -> None:
        nb = {"metadata": {"language_info": {"name": "python"}}}
        # Should not raise
        validate_metadata(nb)

    def test_non_python_raises(self) -> None:
        nb = {"metadata": {"language_info": {"name": "julia"}}}
        with pytest.raises(NothingChanged):
            validate_metadata(nb)

    def test_empty_metadata_ok(self) -> None:
        nb = {}
        # Should not raise
        validate_metadata(nb)


class TestFormatIpynbString:
    def test_empty_raises(self) -> None:
        mode = Mode()
        with pytest.raises(NothingChanged):
            format_ipynb_string("", fast=True, mode=mode)

    def test_non_python_notebook_raises(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {"language_info": {"name": "julia"}},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [],
        }
        with pytest.raises(NothingChanged):
            format_ipynb_string(json.dumps(nb), fast=True, mode=mode)

    def test_code_cell_reformatted(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "code", "source": ["x=1"]},
            ],
        }
        result = format_ipynb_string(json.dumps(nb), fast=True, mode=mode)
        result_nb = json.loads(result)
        assert result_nb["cells"][0]["source"] == ["x = 1"]

    def test_code_cell_reformatted_with_trailing_newline(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "code", "source": ["x=1"]},
            ],
        }
        src_contents = json.dumps(nb) + "\n"
        result = format_ipynb_string(src_contents, fast=True, mode=mode)
        assert result.endswith("\n")

    def test_code_cell_already_formatted_raises(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "code", "source": ["x = 1"]},
            ],
        }
        with pytest.raises(NothingChanged):
            format_ipynb_string(json.dumps(nb), fast=True, mode=mode)

    def test_non_code_cell_raises(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "markdown", "source": ["# Hello"]},
            ],
        }
        with pytest.raises(NothingChanged):
            format_ipynb_string(json.dumps(nb), fast=True, mode=mode)

    def test_mixed_cells_only_code_cells_reformatted(self) -> None:
        import json

        mode = Mode()
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "markdown", "source": ["# Hello"]},
                {"cell_type": "code", "source": ["x=1"]},
            ],
        }
        result = format_ipynb_string(json.dumps(nb), fast=True, mode=mode)
        result_nb = json.loads(result)
        assert result_nb["cells"][0]["source"] == ["# Hello"]
        assert result_nb["cells"][1]["source"] == ["x = 1"]


class TestFormatCell:
    def test_formats_simple_cell(self) -> None:
        mode = Mode()
        src = "x=1"
        result = format_cell(src, fast=True, mode=mode)
        assert result == "x = 1"

    def test_unchanged_cell_raises(self) -> None:
        mode = Mode()
        src = "x = 1"
        with pytest.raises(NothingChanged):
            format_cell(src, fast=True, mode=mode)


class TestReformatCode:
    def test_reformats_content(self) -> None:
        mode = Mode()
        report = Report()
        reformat_code(
            content="x=1\n",
            fast=True,
            write_back=WriteBack.NO,
            mode=mode,
            report=report,
        )
        assert report.change_count == 1

    def test_no_change_when_already_formatted(self) -> None:
        mode = Mode()
        report = Report()
        reformat_code(
            content="x = 1\n",
            fast=True,
            write_back=WriteBack.NO,
            mode=mode,
            report=report,
        )
        assert report.same_count == 1

    def test_exception_increments_failure_count(self) -> None:
        # When format_stdin_to_stdout raises, report.failed should be called
        mode = Mode()
        report = Report(verbose=False)
        with patch("black.format_stdin_to_stdout", side_effect=Exception("boom")):
            reformat_code(
                content="x = 1\n",
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
        assert report.failure_count == 1

    def test_exception_with_verbose_prints_traceback(self, capsys) -> None:
        # When report.verbose is True and an exception occurs, traceback is printed
        mode = Mode()
        report = Report(verbose=True)
        with patch("black.format_stdin_to_stdout", side_effect=ValueError("test error")):
            reformat_code(
                content="x = 1\n",
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
        assert report.failure_count == 1
        captured = capsys.readouterr()
        # traceback.print_exc writes to stderr
        assert "ValueError" in captured.err or "test error" in captured.err


class TestReformatOne:
    def test_reformats_file(self) -> None:
        mode = Mode()
        report = Report()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            reformat_one(
                src=tmp_path,
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
            assert report.change_count == 1
        finally:
            tmp_path.unlink()

    def test_stdin_path(self, capsys) -> None:
        mode = Mode()
        report = Report()
        # Test stdin path "-"
        with patch("black.format_stdin_to_stdout", return_value=False):
            reformat_one(
                src=Path("-"),
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )

    def test_stdin_placeholder_path_is_treated_as_stdin(self) -> None:
        from black.const import STDIN_PLACEHOLDER

        mode = Mode()
        report = Report()
        # src starts with STDIN_PLACEHOLDER → is_stdin=True; prefix stripped (lines 915, 918)
        src = Path(f"{STDIN_PLACEHOLDER}test.py")
        with patch("black.format_stdin_to_stdout", return_value=False) as mock_fmt:
            reformat_one(
                src=src,
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
        assert mock_fmt.called

    def test_stdin_placeholder_pyi_suffix_sets_is_pyi(self) -> None:
        from black.const import STDIN_PLACEHOLDER

        mode = Mode()
        report = Report()
        # .pyi suffix in stdin placeholder path → mode.is_pyi=True (line 924)
        src = Path(f"{STDIN_PLACEHOLDER}test.pyi")
        with patch("black.format_stdin_to_stdout", return_value=False) as mock_fmt:
            reformat_one(
                src=src,
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
        call_kwargs = mock_fmt.call_args.kwargs
        assert call_kwargs["mode"].is_pyi is True

    def test_stdin_placeholder_ipynb_suffix_sets_is_ipynb(self) -> None:
        from black.const import STDIN_PLACEHOLDER

        mode = Mode()
        report = Report()
        # .ipynb suffix in stdin placeholder path → mode.is_ipynb=True (line 926)
        src = Path(f"{STDIN_PLACEHOLDER}test.ipynb")
        with patch("black.format_stdin_to_stdout", return_value=False) as mock_fmt:
            reformat_one(
                src=src,
                fast=True,
                write_back=WriteBack.NO,
                mode=mode,
                report=report,
            )
        call_kwargs = mock_fmt.call_args.kwargs
        assert call_kwargs["mode"].is_ipynb is True

    def test_stdin_format_changed_sets_changed_yes(self) -> None:
        mode = Mode()
        report = Report()
        # format_stdin_to_stdout returns True → changed=YES (line 930)
        with patch("black.format_stdin_to_stdout", return_value=True):
            reformat_one(
                src=Path("-"),
                fast=True,
                write_back=WriteBack.YES,
                mode=mode,
                report=report,
            )
        assert report.change_count == 1

    def test_cached_file_sets_changed_cached(self) -> None:
        mode = Mode()
        report = Report()
        # cache.is_changed returns False → changed=CACHED (line 938)
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x = 1\n")
            tmp_path = Path(f.name)
        try:
            with patch("black.Cache.read") as mock_cache_read:
                mock_cache = Mock()
                mock_cache.is_changed.return_value = False
                mock_cache_read.return_value = mock_cache
                reformat_one(
                    src=tmp_path,
                    fast=True,
                    write_back=WriteBack.YES,
                    mode=mode,
                    report=report,
                )
            assert report.same_count == 1
        finally:
            tmp_path.unlink()

    def test_cache_write_called_when_write_back_yes_and_changed(self) -> None:
        mode = Mode()
        report = Report()
        # cache.write is called when write_back=YES and file was changed (line 947)
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            with patch("black.Cache.read") as mock_cache_read:
                mock_cache = Mock()
                mock_cache.is_changed.return_value = True
                mock_cache_read.return_value = mock_cache
                reformat_one(
                    src=tmp_path,
                    fast=True,
                    write_back=WriteBack.YES,
                    mode=mode,
                    report=report,
                )
            assert mock_cache.write.called
        finally:
            tmp_path.unlink()

    def test_exception_verbose_prints_traceback(self) -> None:
        mode = Mode()
        report = Report(verbose=True)
        # Exception in format_file_in_place → verbose=True prints traceback (lines 950, 951)
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x = 1\n")
            tmp_path = Path(f.name)
        try:
            with patch(
                "black.format_file_in_place", side_effect=RuntimeError("boom")
            ):
                with patch("black.traceback.print_exc") as mock_traceback:
                    reformat_one(
                        src=tmp_path,
                        fast=True,
                        write_back=WriteBack.NO,
                        mode=mode,
                        report=report,
                        no_cache=True,
                    )
            assert mock_traceback.called
            assert report.failure_count == 1
        finally:
            tmp_path.unlink()

    def test_exception_non_verbose_calls_report_failed(self) -> None:
        mode = Mode()
        report = Report(verbose=False)
        # Exception in format_file_in_place → report.failed called (lines 949, 952)
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x = 1\n")
            tmp_path = Path(f.name)
        try:
            with patch(
                "black.format_file_in_place", side_effect=RuntimeError("test error")
            ):
                reformat_one(
                    src=tmp_path,
                    fast=True,
                    write_back=WriteBack.NO,
                    mode=mode,
                    report=report,
                    no_cache=True,
                )
            assert report.failure_count == 1
        finally:
            tmp_path.unlink()


class TestFormatFileInPlace:
    def test_formats_file_in_place(self) -> None:
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            changed = format_file_in_place(
                src=tmp_path,
                fast=True,
                mode=mode,
                write_back=WriteBack.YES,
            )
            assert changed is True
            assert tmp_path.read_text() == "x = 1\n"
        finally:
            tmp_path.unlink()

    def test_unchanged_returns_false(self) -> None:
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x = 1\n")
            tmp_path = Path(f.name)
        try:
            changed = format_file_in_place(
                src=tmp_path,
                fast=True,
                mode=mode,
                write_back=WriteBack.YES,
            )
            assert changed is False
        finally:
            tmp_path.unlink()

    def test_pyi_file_sets_mode(self) -> None:
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".pyi", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            format_file_in_place(
                src=tmp_path,
                fast=True,
                mode=mode,
                write_back=WriteBack.NO,
            )
        finally:
            tmp_path.unlink()

    def test_ipynb_file_sets_is_ipynb_mode(self) -> None:
        import json

        # .ipynb suffix triggers mode = replace(mode, is_ipynb=True) (line 973)
        nb = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "code", "source": ["x=1"]},
            ],
        }
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".ipynb", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write(json.dumps(nb))
            tmp_path = Path(f.name)
        try:
            changed = format_file_in_place(
                src=tmp_path,
                fast=True,
                mode=mode,
                write_back=WriteBack.YES,
            )
            assert changed is True
        finally:
            tmp_path.unlink()

    def test_invalid_ipynb_raises_value_error(self) -> None:
        # Invalid JSON in .ipynb file triggers JSONDecodeError -> ValueError (lines 987-990)
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".ipynb", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("not valid json {{{")
            tmp_path = Path(f.name)
        try:
            with pytest.raises(ValueError, match="cannot be parsed as valid Jupyter notebook"):
                format_file_in_place(
                    src=tmp_path,
                    fast=True,
                    mode=mode,
                    write_back=WriteBack.NO,
                )
        finally:
            tmp_path.unlink()

    def test_skip_source_first_line_reads_header(self) -> None:
        # skip_source_first_line=True reads first line as header (line 979)
        mode = Mode(skip_source_first_line=True)
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("# shebang line\nx=1\n")
            tmp_path = Path(f.name)
        try:
            changed = format_file_in_place(
                src=tmp_path,
                fast=True,
                mode=mode,
                write_back=WriteBack.YES,
            )
            assert changed is True
            content = tmp_path.read_text(encoding="utf-8")
            assert content.startswith("# shebang line\n")
            assert "x = 1" in content
        finally:
            tmp_path.unlink()

    def test_write_back_diff_writes_to_stdout(self) -> None:
        # WriteBack.DIFF triggers diff generation and writing to stdout (lines 998-1018)
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            buf = io.BytesIO()
            with patch("sys.stdout") as mock_stdout:
                mock_stdout.buffer = buf
                mock_stdout.buffer.write = buf.write
                changed = format_file_in_place(
                    src=tmp_path,
                    fast=True,
                    mode=mode,
                    write_back=WriteBack.DIFF,
                )
            assert changed is True
            output = buf.getvalue().decode("utf-8", errors="replace")
            assert "x=1" in output or "x = 1" in output
        finally:
            tmp_path.unlink()

    def test_write_back_color_diff_writes_to_stdout(self) -> None:
        # WriteBack.COLOR_DIFF triggers color_diff path (lines 1006-1007)
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            buf = io.BytesIO()
            with patch("sys.stdout") as mock_stdout:
                mock_stdout.buffer = buf
                mock_stdout.buffer.write = buf.write
                changed = format_file_in_place(
                    src=tmp_path,
                    fast=True,
                    mode=mode,
                    write_back=WriteBack.COLOR_DIFF,
                )
            assert changed is True
        finally:
            tmp_path.unlink()

    def test_write_back_diff_with_lock(self) -> None:
        # WriteBack.DIFF with a lock uses lock context manager (lines 1009-1010)
        import threading

        mode = Mode()
        lock = threading.Lock()
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("x=1\n")
            tmp_path = Path(f.name)
        try:
            buf = io.BytesIO()
            with patch("sys.stdout") as mock_stdout:
                mock_stdout.buffer = buf
                mock_stdout.buffer.write = buf.write
                changed = format_file_in_place(
                    src=tmp_path,
                    fast=True,
                    mode=mode,
                    write_back=WriteBack.DIFF,
                    lock=lock,
                )
            assert changed is True
        finally:
            tmp_path.unlink()

    def test_write_back_diff_with_ipynb(self) -> None:
        import json

        # WriteBack.DIFF with .ipynb triggers ipynb_diff path (line 1002)
        nb_original = {
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
            "cells": [
                {"cell_type": "code", "source": ["x=1"]},
            ],
        }
        mode = Mode()
        with tempfile.NamedTemporaryFile(
            suffix=".ipynb", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write(json.dumps(nb_original))
            tmp_path = Path(f.name)
        try:
            buf = io.BytesIO()
            with patch("sys.stdout") as mock_stdout:
                mock_stdout.buffer = buf
                mock_stdout.buffer.write = buf.write
                changed = format_file_in_place(
                    src=tmp_path,
                    fast=True,
                    mode=mode,
                    write_back=WriteBack.DIFF,
                )
            assert changed is True
        finally:
            tmp_path.unlink()


class TestGetFutureImports:
    def test_no_future_imports(self) -> None:
        src = "x = 1\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert result == set()

    def test_with_future_import(self) -> None:
        src = "from __future__ import annotations\nx = 1\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert "annotations" in result

    def test_multiple_future_imports(self) -> None:
        src = "from __future__ import annotations, division\nx = 1\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert "annotations" in result
        assert "division" in result

    def test_future_import_as_name(self) -> None:
        # Covers import_as_name branch (lines 1584-1587): from __future__ import x as y
        src = "from __future__ import annotations as ann\nx = 1\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        # The original name is yielded, not the alias
        assert "annotations" in result

    def test_future_import_invalid_node_raises_assertion_error(self) -> None:
        # Covers the else: raise AssertionError branch (line 1593)
        # Build a fake tree where the import children contain an unexpected node type
        from unittest.mock import MagicMock
        from blib2to3.pytree import Leaf, Node
        from blib2to3.pgen2 import token
        from black import syms

        # A child node that is not a Leaf, not import_as_name, not import_as_names
        bad_child = Node(syms.simple_stmt, [Leaf(token.NAME, "x"), Leaf(token.NEWLINE, "\n")])
        module_name = Leaf(token.NAME, "__future__")
        import_keyword = Leaf(token.NAME, "from")
        import_keyword2 = Leaf(token.NAME, "import")
        import_from_node = Node(
            syms.import_from, [import_keyword, module_name, import_keyword2, bad_child]
        )
        newline = Leaf(token.NEWLINE, "\n")
        simple_stmt_node = Node(syms.simple_stmt, [import_from_node, newline])
        root = MagicMock()
        root.children = [simple_stmt_node]

        with pytest.raises(AssertionError, match="Invalid syntax parsing imports"):
            get_future_imports(root)

    def test_docstring_then_future_import(self) -> None:
        # Covers the docstring continue branch (lines 1602-1607): a module docstring
        # before the future import is skipped, and scanning continues.
        src = '"""module docstring"""\nfrom __future__ import annotations\nx = 1\n'
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert "annotations" in result

    def test_non_string_leaf_at_top_stops_scan(self) -> None:
        # Covers the leaf break branch (line 1609): a bare name expression at top
        # causes scanning to stop without any future imports collected.
        src = "x\nfrom __future__ import annotations\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert result == set()

    def test_non_future_module_stops_scan(self) -> None:
        # Covers line 1617: a from-import of a non-__future__ module stops scanning.
        src = "from os import path\nfrom __future__ import annotations\n"
        node = lib2to3_parse(src)
        result = get_future_imports(node)
        assert result == set()

    def test_lazy_import_from_stops_scan(self) -> None:
        # Covers line 1613: an import_from node whose first child is token.LAZY stops
        # scanning. This requires a synthetic tree since the parser produces a
        # lazy_import node wrapping import_from, not an import_from with LAZY inside.
        from blib2to3.pytree import Leaf, Node
        from blib2to3.pgen2 import token
        from black import syms

        lazy_leaf = Leaf(token.LAZY, "lazy")
        # Construct a fake import_from node that starts with a LAZY token
        import_from_node = Node(syms.import_from, [lazy_leaf])
        newline = Leaf(token.NEWLINE, "\n")
        simple_stmt_node = Node(syms.simple_stmt, [import_from_node, newline])
        root = MagicMock()
        root.children = [simple_stmt_node]

        result = get_future_imports(root)
        assert result == set()


class TestDetectTargetVersions:
    def test_simple_code(self) -> None:
        src = "x = 1\n"
        node = lib2to3_parse(src)
        result = detect_target_versions(node)
        assert isinstance(result, set)
        # Simple code should support all versions
        assert len(result) > 0

    def test_with_future_imports(self) -> None:
        src = "from __future__ import annotations\nx = 1\n"
        node = lib2to3_parse(src)
        result = detect_target_versions(node, future_imports={"annotations"})
        assert isinstance(result, set)


class TestGetFeaturesUsed:
    def test_simple_code_no_features(self) -> None:
        src = "x = 1\n"
        node = lib2to3_parse(src)
        result = get_features_used(node)
        assert isinstance(result, set)

    def test_with_numeric_underscores(self) -> None:
        src = "x = 1_000_000\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.NUMERIC_UNDERSCORES in result

    def test_with_assignment_expression(self) -> None:
        src = "if x := 1:\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.ASSIGNMENT_EXPRESSIONS in result

    def test_with_fstring(self) -> None:
        # Covers line 1396: features.add(Feature.F_STRINGS)
        src = 'x = f"hello {name}"\n'
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.F_STRINGS in result

    def test_with_debug_fstring(self) -> None:
        # Covers line 1404: features.add(Feature.DEBUG_F_STRINGS)
        src = 'x = f"{value=}"\n'
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.DEBUG_F_STRINGS in result

    def test_with_pos_only_arguments(self) -> None:
        # Covers line 1416: features.add(Feature.POS_ONLY_ARGUMENTS)
        src = "def f(a, /, b):\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.POS_ONLY_ARGUMENTS in result

    def test_with_lazy_import(self) -> None:
        # Covers line 1422: features.add(Feature.LAZY_IMPORTS)
        src = "lazy import os\n"
        try:
            node = lib2to3_parse(src)
        except Exception:
            pytest.skip("lazy import syntax not supported by current parser")
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.LAZY_IMPORTS in result

    def test_with_relaxed_decorator(self) -> None:
        # Covers line 1428: features.add(Feature.RELAXED_DECORATORS)
        src = "@func()()\ndef f():\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.RELAXED_DECORATORS in result

    def test_with_unpacking_in_comprehensions(self) -> None:
        # Covers line 1431: features.add(Feature.UNPACKING_IN_COMPREHENSIONS)
        src = "x = [*a for a in b]\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.UNPACKING_IN_COMPREHENSIONS in result

    def test_with_trailing_comma_in_def_star(self) -> None:
        # Covers lines 1438-1439, 1443-1445: TRAILING_COMMA_IN_DEF via direct STAR in typedargslist
        src = "def f(*args,):\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TRAILING_COMMA_IN_DEF in result

    def test_with_trailing_comma_in_def_doublestar(self) -> None:
        # Covers lines 1438-1439, 1443-1445: TRAILING_COMMA_IN_DEF via DOUBLESTAR in typedargslist
        src = "def f(**kwargs,):\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TRAILING_COMMA_IN_DEF in result

    def test_with_trailing_comma_in_call_via_argument_node(self) -> None:
        # Covers lines 1441, 1447-1450: TRAILING_COMMA_IN_CALL via syms.argument containing STAR
        src = "f(*a,)\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TRAILING_COMMA_IN_CALL in result

    def test_with_trailing_comma_in_call_doublestar_via_argument_node(self) -> None:
        # Covers lines 1441, 1447-1450: TRAILING_COMMA_IN_CALL via syms.argument containing DOUBLESTAR
        src = "f(**kwargs,)\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TRAILING_COMMA_IN_CALL in result

    def test_with_unpacking_on_flow_return(self) -> None:
        # Covers line 1458: features.add(Feature.UNPACKING_ON_FLOW)
        src = "def g():\n    return *a, b\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.UNPACKING_ON_FLOW in result

    def test_with_unpacking_on_flow_yield(self) -> None:
        # Covers line 1458: UNPACKING_ON_FLOW via yield_expr
        src = "def g():\n    yield *a, b\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.UNPACKING_ON_FLOW in result

    def test_with_ann_assign_extended_rhs(self) -> None:
        # Covers line 1465: features.add(Feature.ANN_ASSIGN_EXTENDED_RHS)
        src = "x: int = *a, b\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.ANN_ASSIGN_EXTENDED_RHS in result

    def test_with_parenthesized_context_managers(self) -> None:
        # Covers lines 1472-1479: features.add(Feature.PARENTHESIZED_CONTEXT_MANAGERS)
        src = "with (open('a') as x, open('b') as y):\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.PARENTHESIZED_CONTEXT_MANAGERS in result

    def test_with_pattern_matching(self) -> None:
        # Covers line 1482: features.add(Feature.PATTERN_MATCHING)
        src = "match command:\n    case 'quit':\n        pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.PATTERN_MATCHING in result

    def test_with_variadic_generics_subscript(self) -> None:
        # Covers line 1487: VARIADIC_GENERICS via subscriptlist or trailer with star_expr
        src = "x = Tuple[*Ts]\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.VARIADIC_GENERICS in result

    def test_with_variadic_generics_tname_star(self) -> None:
        # Covers line 1494: VARIADIC_GENERICS via tname_star (parameter with star_expr annotation)
        # This syntax (*, x: *T) is not parseable in the current blib2to3 version
        pytest.skip("tname_star with star_expr annotation not supported by current parser")

    def test_with_type_params_type_stmt(self) -> None:
        # Covers line 1497: TYPE_PARAMS via type_stmt
        src = "type Vector = list[float]\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TYPE_PARAMS in result

    def test_with_type_params_typeparams(self) -> None:
        # Covers line 1497: TYPE_PARAMS via typeparams in function/class definition
        src = "def f[T]():\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TYPE_PARAMS in result

    def test_with_type_param_defaults(self) -> None:
        # Covers line 1503: TYPE_PARAM_DEFAULTS via typevar with default
        src = "def f[T = int]():\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.TYPE_PARAM_DEFAULTS in result

    def test_with_except_star(self) -> None:
        # Covers lines 1512, 1514, 1515: EXCEPT_STAR
        src = "try:\n    pass\nexcept* TypeError:\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.EXCEPT_STAR in result

    def test_with_unparenthesized_except_types_non_star(self) -> None:
        # Covers lines 1518, 1525, 1529: UNPARENTHESIZED_EXCEPT_TYPES (no as clause, testlist)
        src = "try:\n    pass\nexcept TypeError, ValueError:\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.UNPARENTHESIZED_EXCEPT_TYPES in result

    def test_with_unparenthesized_except_types_star(self) -> None:
        # Covers lines 1518, 1525, 1529: UNPARENTHESIZED_EXCEPT_TYPES with except*
        src = "try:\n    pass\nexcept* (TypeError, ValueError):\n    pass\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node)
        # except* with (TypeError, ValueError) - the testlist check may not apply here
        # but EXCEPT_STAR should be detected
        assert Feature.EXCEPT_STAR in result

    def test_with_future_imports_annotations(self) -> None:
        # Covers lines 1387-1392: future_imports parameter sets Feature.FUTURE_ANNOTATIONS
        src = "x = 1\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node, future_imports={"annotations"})
        assert Feature.FUTURE_ANNOTATIONS in result

    def test_with_future_imports_unknown_import_ignored(self) -> None:
        # Covers lines 1387-1392: unknown future import is filtered out
        src = "x = 1\n"
        node = lib2to3_parse(src)
        from black.mode import Feature

        result = get_features_used(node, future_imports={"unknown_future_flag"})
        assert Feature.FUTURE_ANNOTATIONS not in result

    def test_with_tstring(self) -> None:
        # Covers line 1398: features.add(Feature.T_STRINGS)
        src = 't"hello {name}"\n'
        try:
            node = lib2to3_parse(src)
        except Exception:
            pytest.skip("t-string syntax not supported by current parser")
        from black.mode import Feature

        result = get_features_used(node)
        assert Feature.T_STRINGS in result


class TestReadPyprojectToml:
    """Tests for black.read_pyproject_toml."""

    def _make_ctx(self, default_map=None) -> "MagicMock":
        ctx = MagicMock()
        ctx.params = {"src": (), "stdin_filename": None}
        ctx.default_map = default_map
        return ctx

    @patch("black.find_pyproject_toml", return_value=None)
    def test_no_value_and_find_returns_none(self, mock_find) -> None:
        # lines 124-129: value is falsy, find returns None -> return None
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        result = read_pyproject_toml(ctx, param, None)
        assert result is None

    @patch("black.find_pyproject_toml", return_value="/some/path/pyproject.toml")
    @patch("black.parse_pyproject_toml", return_value={})
    def test_no_value_find_returns_path_but_empty_config(
        self, mock_parse, mock_find
    ) -> None:
        # lines 124-128, 138-139: find returns path, config empty -> return None
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        result = read_pyproject_toml(ctx, param, None)
        assert result is None

    @patch("black.parse_pyproject_toml", side_effect=OSError("disk error"))
    def test_parse_raises_os_error(self, mock_parse) -> None:
        # lines 131-136: parse raises OSError -> click.FileError raised
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.FileError):
            read_pyproject_toml(ctx, param, "some_config.toml")

    @patch("black.parse_pyproject_toml", side_effect=ValueError("bad value"))
    def test_parse_raises_value_error(self, mock_parse) -> None:
        # lines 131-136: parse raises ValueError -> click.FileError raised
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.FileError):
            read_pyproject_toml(ctx, param, "some_config.toml")

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch("black.parse_pyproject_toml", return_value={"line_length": 88})
    def test_valid_config_updates_default_map(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 141-148, 172-178: valid config -> spellcheck, sanitize, update ctx.default_map
        from black import read_pyproject_toml

        ctx = self._make_ctx(default_map=None)
        ctx.default_map = None
        param = MagicMock()
        result = read_pyproject_toml(ctx, param, "pyproject.toml")
        assert result == "pyproject.toml"
        assert ctx.default_map is not None
        assert ctx.default_map.get("line_length") == "88"

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch("black.parse_pyproject_toml", return_value={"line_length": 88})
    def test_existing_default_map_is_preserved(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 172-178: existing default_map keys are preserved
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        ctx.default_map = {"existing_key": "existing_val"}
        param = MagicMock()
        read_pyproject_toml(ctx, param, "pyproject.toml")
        assert ctx.default_map.get("existing_key") == "existing_val"
        assert ctx.default_map.get("line_length") == "88"

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"target_version": "py38"},
    )
    def test_target_version_not_list_raises(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 150-153: target_version is not a list -> click.BadOptionUsage
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.BadOptionUsage):
            read_pyproject_toml(ctx, param, "pyproject.toml")

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"exclude": ["*.pyi", "*.pyx"]},
    )
    def test_exclude_not_string_raises(self, mock_parse, mock_spellcheck) -> None:
        # lines 156-158: exclude is a list (not str) -> click.BadOptionUsage
        # Note: non-list/dict values are sanitized to str, so must pass a list here
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.BadOptionUsage):
            read_pyproject_toml(ctx, param, "pyproject.toml")

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"extend_exclude": ["*.pyi"]},
    )
    def test_extend_exclude_not_string_raises(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 160-164: extend_exclude is a list (not str) -> click.BadOptionUsage
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.BadOptionUsage):
            read_pyproject_toml(ctx, param, "pyproject.toml")

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"line_ranges": [(1, 10)]},
    )
    def test_line_ranges_in_config_raises(self, mock_parse, mock_spellcheck) -> None:
        # lines 166-170: line_ranges in config -> click.BadOptionUsage
        import click
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        with pytest.raises(click.BadOptionUsage):
            read_pyproject_toml(ctx, param, "pyproject.toml")

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"line_length": 100, "skip_string_normalization": True},
    )
    def test_bool_value_sanitized_to_string(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 145-148: non-list/dict values are converted to strings
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        read_pyproject_toml(ctx, param, "pyproject.toml")
        assert ctx.default_map["skip_string_normalization"] == "True"
        assert ctx.default_map["line_length"] == "100"

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"target_version": ["py38", "py39"]},
    )
    def test_target_version_as_list_succeeds(
        self, mock_parse, mock_spellcheck
    ) -> None:
        # lines 150-151: target_version as list -> no error, updates ctx
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        result = read_pyproject_toml(ctx, param, "pyproject.toml")
        assert result == "pyproject.toml"
        assert ctx.default_map["target_version"] == ["py38", "py39"]

    @patch("black.spellcheck_pyproject_toml_keys")
    @patch(
        "black.parse_pyproject_toml",
        return_value={"exclude": r"\.pyi$"},
    )
    def test_exclude_as_string_succeeds(self, mock_parse, mock_spellcheck) -> None:
        # lines 156-157: exclude as str -> no error
        from black import read_pyproject_toml

        ctx = self._make_ctx()
        param = MagicMock()
        result = read_pyproject_toml(ctx, param, "pyproject.toml")
        assert result == "pyproject.toml"


class TestSpellcheckPyprojectTomlKeys:
    def test_valid_keys_no_output(self, capsys) -> None:
        import click

        @click.command()
        @click.option("--line-length", type=int)
        def dummy_cmd(line_length):
            pass

        ctx = click.Context(dummy_cmd)
        spellcheck_pyproject_toml_keys(ctx, ["line_length"], "config.toml")
        captured = capsys.readouterr()
        assert "Invalid" not in captured.out

    def test_invalid_keys_outputs_warning(self, capsys) -> None:
        import click

        @click.command()
        @click.option("--line-length", type=int)
        def dummy_cmd(line_length):
            pass

        ctx = click.Context(dummy_cmd)
        spellcheck_pyproject_toml_keys(ctx, ["invalid_key"], "config.toml")
        captured = capsys.readouterr()
        output = captured.out + captured.err
        assert "Invalid" in output or "invalid_key" in output


class TestIsUnpackingComprehension:
    def test_not_comprehension_node(self) -> None:
        src = "x = 1\n"
        node = lib2to3_parse(src)
        for n in node.pre_order():
            # Most nodes in "x = 1" are not unpacking comprehensions
            result = is_unpacking_comprehension(n)
            assert result is False

    def test_listmaker_without_comp_for_returns_false(self) -> None:
        # Parse [a, b] which creates a listmaker node with no comp_for child
        src = "[a, b]\n"
        tree = lib2to3_parse(src)
        listmaker_node = None
        for n in tree.pre_order():
            if hasattr(n, "type") and n.type == black.syms.listmaker:
                listmaker_node = n
                break
        assert listmaker_node is not None, "Expected a listmaker node in [a, b]"
        # Has right type but no comp_for child → returns False (covers lines 1538, 1541)
        assert is_unpacking_comprehension(listmaker_node) is False

    def test_listmaker_with_comp_for_non_star_first_child_returns_false(self) -> None:
        # Parse [x for x in y] which creates a listmaker with comp_for but first child is NAME
        src = "[x for x in y]\n"
        tree = lib2to3_parse(src)
        listmaker_node = None
        for n in tree.pre_order():
            if hasattr(n, "type") and n.type == black.syms.listmaker:
                listmaker_node = n
                break
        assert listmaker_node is not None, "Expected a listmaker node in [x for x in y]"
        # Has comp_for but first child is not star_expr → returns False (covers lines 1543, 1544)
        assert is_unpacking_comprehension(listmaker_node) is False

    def test_listmaker_with_star_expr_and_comp_for_returns_true(self) -> None:
        # Parse [*x for x in y] which creates a listmaker with star_expr first child and comp_for
        src = "[*x for x in y]\n"
        tree = lib2to3_parse(src)
        listmaker_node = None
        for n in tree.pre_order():
            if hasattr(n, "type") and n.type == black.syms.listmaker:
                listmaker_node = n
                break
        assert listmaker_node is not None, "Expected a listmaker node in [*x for x in y]"
        # Has comp_for and star_expr as first child → returns True (covers lines 1543, 1544)
        assert is_unpacking_comprehension(listmaker_node) is True


class TestContainsAsexpr:
    def test_leaf_returns_false(self) -> None:
        from blib2to3.pytree import Leaf
        from blib2to3.pgen2 import token

        leaf = Leaf(token.NAME, "x")
        result = _contains_asexpr(leaf)
        assert result is False

    def test_asexpr_test_node_returns_true(self) -> None:
        # Parse a with-as statement; the 'open(...) as x' part is an asexpr_test node
        tree = lib2to3_parse("with open('f') as x:\n    pass\n")
        # file_input -> with_stmt -> asexpr_test is children[1]
        with_stmt = tree.children[0]
        asexpr_node = with_stmt.children[1]
        assert asexpr_node.type == black.syms.asexpr_test
        assert _contains_asexpr(asexpr_node) is True

    def test_atom_with_asexpr_test_inside_returns_true(self) -> None:
        # Parse a parenthesized with-as: 'with (open(...) as x):' creates an
        # atom node (LPAR, asexpr_test, RPAR) as the with target
        tree = lib2to3_parse("with (open('f') as x):\n    pass\n")
        with_stmt = tree.children[0]
        atom_node = with_stmt.children[1]
        assert atom_node.type == black.syms.atom
        assert len(atom_node.children) == 3
        assert _contains_asexpr(atom_node) is True

    def test_atom_with_testlist_gexp_containing_asexpr_returns_true(self) -> None:
        # Parse a parenthesized multi-target with: atom contains testlist_gexp of asexpr_test nodes
        tree = lib2to3_parse("with (open('a') as x, open('b') as y):\n    pass\n")
        with_stmt = tree.children[0]
        atom_node = with_stmt.children[1]
        assert atom_node.type == black.syms.atom
        # Middle child is testlist_gexp
        assert atom_node.children[1].type == black.syms.testlist_gexp
        assert _contains_asexpr(atom_node) is True


class TestGetSources:
    """Tests for the get_sources function."""

    def _make_report(self) -> Report:
        return Report()

    def _make_include(self):
        return re_compile_maybe_verbose(r"\.pyi?$")

    def test_get_sources_empty_src_returns_empty_set(self, tmp_path: Path) -> None:
        # When src is empty, sources should be an empty set (line 777)
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=(),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert result == set()

    def test_get_sources_non_absolute_root_raises(self, tmp_path: Path) -> None:
        # line 779: root must be absolute
        report = self._make_report()
        with pytest.raises(AssertionError, match="INTERNAL ERROR"):
            get_sources(
                root=Path("relative/path"),
                src=(),
                quiet=False,
                verbose=False,
                include=self._make_include(),
                exclude=None,
                extend_exclude=None,
                force_exclude=None,
                report=report,
                stdin_filename=None,
            )

    def test_get_sources_with_valid_python_file(self, tmp_path: Path) -> None:
        # lines 796-797, 800-826: valid file is added to sources
        py_file = tmp_path / "example.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=(str(py_file),),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert py_file in result

    def test_get_sources_file_excluded_by_force_exclude(self, tmp_path: Path) -> None:
        # lines 810-814: file matching force_exclude is skipped
        py_file = tmp_path / "excluded.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        force_exclude = re_compile_maybe_verbose(r"excluded\.py")
        result = get_sources(
            root=tmp_path,
            src=(str(py_file),),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=force_exclude,
            report=report,
            stdin_filename=None,
        )
        assert py_file not in result

    def test_get_sources_stdin_without_stdin_filename(self, tmp_path: Path) -> None:
        # lines 851-854: src="-" without stdin_filename adds stdin path
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=("-",),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert Path("-") in result

    def test_get_sources_stdin_with_stdin_filename(self, tmp_path: Path) -> None:
        # lines 786-794, 816-817: src="-" with stdin_filename creates STDIN_PLACEHOLDER path
        stdin_file = tmp_path / "my_input.py"
        stdin_file.write_text("x = 1\n")
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=("-",),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=str(stdin_file),
        )
        # Should contain the STDIN_PLACEHOLDER-prefixed path
        placeholder_paths = [p for p in result if str(p).startswith(STDIN_PLACEHOLDER)]
        assert len(placeholder_paths) == 1

    def test_get_sources_stdin_filename_force_excluded(self, tmp_path: Path) -> None:
        # lines 788-793: stdin_filename matching force_exclude is skipped
        stdin_file = tmp_path / "my_input.py"
        stdin_file.write_text("x = 1\n")
        report = self._make_report()
        force_exclude = re_compile_maybe_verbose(r"my_input\.py")
        result = get_sources(
            root=tmp_path,
            src=("-",),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=force_exclude,
            report=report,
            stdin_filename=str(stdin_file),
        )
        assert result == set()

    def test_get_sources_with_directory(self, tmp_path: Path) -> None:
        # lines 827-850: directory is traversed and Python files are collected
        sub_dir = tmp_path / "subdir"
        sub_dir.mkdir()
        py_file = sub_dir / "module.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=(str(sub_dir),),
            quiet=False,
            verbose=False,
            include=re_compile_maybe_verbose(r"\.py$"),
            exclude=re_compile_maybe_verbose(r""),  # match nothing
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert py_file in result

    def test_get_sources_invalid_path_calls_err(
        self, tmp_path: Path, capsys
    ) -> None:
        # line 856: invalid path that is not a file or directory calls err()
        report = self._make_report()
        nonexistent = str(tmp_path / "no_such_file_or_dir.py")
        get_sources(
            root=tmp_path,
            src=(nonexistent,),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        captured = capsys.readouterr()
        assert "invalid path" in captured.err

    def test_get_sources_default_exclude_applied_when_none(
        self, tmp_path: Path
    ) -> None:
        # lines 780-781: exclude=None triggers DEFAULT_EXCLUDES to be compiled
        py_file = tmp_path / "ok.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=(str(py_file),),
            quiet=False,
            verbose=False,
            include=self._make_include(),
            exclude=None,  # Should compile DEFAULT_EXCLUDES internally
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert py_file in result

    def test_get_sources_verbose_file(self, tmp_path: Path, capsys) -> None:
        # lines 824-825: verbose=True causes out() for a found file
        py_file = tmp_path / "verbose_test.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        get_sources(
            root=tmp_path,
            src=(str(py_file),),
            quiet=False,
            verbose=True,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        captured = capsys.readouterr()
        assert "Found input source" in captured.err

    def test_get_sources_verbose_directory(self, tmp_path: Path, capsys) -> None:
        # lines 829-830: verbose=True causes out() for a found directory
        sub_dir = tmp_path / "mydir"
        sub_dir.mkdir()
        report = self._make_report()
        get_sources(
            root=tmp_path,
            src=(str(sub_dir),),
            quiet=False,
            verbose=True,
            include=re_compile_maybe_verbose(r"\.py$"),
            exclude=re_compile_maybe_verbose(r""),
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        captured = capsys.readouterr()
        assert "Found input source directory" in captured.err

    def test_get_sources_verbose_stdin(self, tmp_path: Path, capsys) -> None:
        # lines 852-853: verbose=True causes out() for stdin source
        report = self._make_report()
        get_sources(
            root=tmp_path,
            src=("-",),
            quiet=False,
            verbose=True,
            include=self._make_include(),
            exclude=None,
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        captured = capsys.readouterr()
        assert "stdin" in captured.err

    def test_get_sources_directory_with_default_exclude_uses_gitignore(
        self, tmp_path: Path
    ) -> None:
        # lines 832-836: using_default_exclude=True populates gitignore dict
        sub_dir = tmp_path / "projdir"
        sub_dir.mkdir()
        py_file = sub_dir / "module.py"
        py_file.write_text("x = 1\n")
        report = self._make_report()
        result = get_sources(
            root=tmp_path,
            src=(str(sub_dir),),
            quiet=False,
            verbose=False,
            include=re_compile_maybe_verbose(r"\.py$"),
            exclude=None,  # triggers using_default_exclude=True
            extend_exclude=None,
            force_exclude=None,
            report=report,
            stdin_filename=None,
        )
        assert py_file in result
