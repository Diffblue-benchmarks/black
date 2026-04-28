"""Tests for black/output.py functions."""
import json
import os
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from black.output import (
    _err,
    _out,
    _splitlines_no_ff,
    color_diff,
    diff,
    dump_to_file,
    err,
    ipynb_diff,
    out,
)


class TestOut:
    def test_out_with_message(self, capsys) -> None:
        # Call out() with a message - should call _out which calls echo to stderr
        with patch("black.output._out") as mock_out:
            out("hello")
            mock_out.assert_called_once_with("hello", nl=True)

    def test_out_none_message(self) -> None:
        with patch("black.output._out") as mock_out:
            out(None)
            mock_out.assert_called_once_with(None, nl=True)

    def test_out_with_nl_false(self) -> None:
        with patch("black.output._out") as mock_out:
            out("hello", nl=False)
            mock_out.assert_called_once_with("hello", nl=False)


class TestErr:
    def test_err_with_message(self) -> None:
        with patch("black.output._err") as mock_err:
            err("an error")
            mock_err.assert_called_once_with("an error", nl=True)

    def test_err_none_message(self) -> None:
        with patch("black.output._err") as mock_err:
            err(None)
            mock_err.assert_called_once_with(None, nl=True)

    def test_err_with_nl_false(self) -> None:
        with patch("black.output._err") as mock_err:
            err("an error", nl=False)
            mock_err.assert_called_once_with("an error", nl=False)


class TestInternalOut:
    def test__out_with_message_adds_bold(self) -> None:
        with patch("black.output.echo") as mock_echo, patch(
            "black.output.style", return_value="styled"
        ) as mock_style:
            _out("hello")
            mock_style.assert_called_once_with("hello", bold=True)
            mock_echo.assert_called_once_with("styled", nl=True, err=True)

    def test__out_with_none_message(self) -> None:
        with patch("black.output.echo") as mock_echo:
            _out(None)
            mock_echo.assert_called_once_with(None, nl=True, err=True)

    def test__out_preserves_existing_bold_style(self) -> None:
        with patch("black.output.echo"), patch(
            "black.output.style", return_value="styled"
        ) as mock_style:
            _out("hello", bold=False)
            mock_style.assert_called_once_with("hello", bold=False)

    def test__out_nl_false(self) -> None:
        with patch("black.output.echo") as mock_echo, patch(
            "black.output.style", return_value="styled"
        ):
            _out("hello", nl=False)
            mock_echo.assert_called_once_with("styled", nl=False, err=True)


class TestInternalErr:
    def test__err_with_message_adds_red(self) -> None:
        with patch("black.output.echo") as mock_echo, patch(
            "black.output.style", return_value="styled_red"
        ) as mock_style:
            _err("error msg")
            mock_style.assert_called_once_with("error msg", fg="red")
            mock_echo.assert_called_once_with("styled_red", nl=True, err=True)

    def test__err_with_none_message(self) -> None:
        with patch("black.output.echo") as mock_echo:
            _err(None)
            mock_echo.assert_called_once_with(None, nl=True, err=True)

    def test__err_preserves_existing_fg_style(self) -> None:
        with patch("black.output.echo"), patch(
            "black.output.style", return_value="styled"
        ) as mock_style:
            _err("error msg", fg="blue")
            mock_style.assert_called_once_with("error msg", fg="blue")

    def test__err_nl_false(self) -> None:
        with patch("black.output.echo") as mock_echo, patch(
            "black.output.style", return_value="styled"
        ):
            _err("error msg", nl=False)
            mock_echo.assert_called_once_with("styled", nl=False, err=True)


class TestSplitlinesNoFf:
    def test_simple_newlines(self) -> None:
        result = _splitlines_no_ff("a\nb\nc\n")
        assert result == ["a\n", "b\n", "c\n"]

    def test_crlf_newlines(self) -> None:
        result = _splitlines_no_ff("a\r\nb\r\n")
        assert result == ["a\r\n", "b\r\n"]

    def test_cr_only_newlines(self) -> None:
        result = _splitlines_no_ff("a\rb\r")
        assert result == ["a\r", "b\r"]

    def test_no_trailing_newline(self) -> None:
        result = _splitlines_no_ff("a\nb")
        assert result == ["a\n", "b"]

    def test_single_line(self) -> None:
        result = _splitlines_no_ff("hello")
        assert result == ["hello"]


class TestDiff:
    def test_diff_no_change(self) -> None:
        result = diff("a\nb\n", "a\nb\n", "file_a", "file_b")
        assert result == ""

    def test_diff_with_change(self) -> None:
        result = diff("a\nb\n", "a\nc\n", "file_a", "file_b")
        assert "file_a" in result
        assert "file_b" in result
        assert "-b\n" in result
        assert "+c\n" in result

    def test_diff_no_newline_at_end(self) -> None:
        result = diff("a\nb", "a\nb", "file_a", "file_b")
        assert result == ""

    def test_diff_with_missing_newline(self) -> None:
        result = diff("a\nb", "a\nc", "file_a", "file_b")
        assert "\\ No newline at end of file\n" in result

    def test_diff_added_lines(self) -> None:
        result = diff("a\n", "a\nb\n", "file_a", "file_b")
        assert "+b\n" in result


class TestColorDiff:
    def test_color_diff_plus_plus_plus(self) -> None:
        result = color_diff("+++ new_file")
        assert "\033[1m" in result
        assert "\033[0m" in result

    def test_color_diff_minus_minus_minus(self) -> None:
        result = color_diff("--- old_file")
        assert "\033[1m" in result
        assert "\033[0m" in result

    def test_color_diff_at_at(self) -> None:
        result = color_diff("@@ -1,3 +1,3 @@")
        assert "\033[36m" in result  # cyan
        assert "\033[0m" in result

    def test_color_diff_added_line(self) -> None:
        result = color_diff("+new line")
        assert "\033[32m" in result  # green
        assert "\033[0m" in result

    def test_color_diff_removed_line(self) -> None:
        result = color_diff("-old line")
        assert "\033[31m" in result  # red
        assert "\033[0m" in result

    def test_color_diff_context_line(self) -> None:
        result = color_diff(" context line")
        assert "\033[" not in result

    def test_color_diff_multiple_lines(self) -> None:
        contents = "+++ new\n--- old\n@@ -1 +1 @@\n+added\n-removed\n context"
        result = color_diff(contents)
        assert "\033[1m+++ new\033[0m" in result
        assert "\033[1m--- old\033[0m" in result
        assert "\033[36m@@ -1 +1 @@\033[0m" in result
        assert "\033[32m+added\033[0m" in result
        assert "\033[31m-removed\033[0m" in result


class TestDumpToFile:
    def test_dump_to_file_single_string(self) -> None:
        path = dump_to_file("hello\n")
        try:
            with open(path, encoding="utf8") as f:
                content = f.read()
            assert content == "hello\n"
        finally:
            os.unlink(path)

    def test_dump_to_file_multiple_strings(self) -> None:
        path = dump_to_file("line1\n", "line2\n")
        try:
            with open(path, encoding="utf8") as f:
                content = f.read()
            assert content == "line1\nline2\n"
        finally:
            os.unlink(path)

    def test_dump_to_file_adds_final_newline(self) -> None:
        path = dump_to_file("no newline")
        try:
            with open(path, encoding="utf8") as f:
                content = f.read()
            assert content == "no newline\n"
        finally:
            os.unlink(path)

    def test_dump_to_file_no_ensure_final_newline(self) -> None:
        path = dump_to_file("no newline", ensure_final_newline=False)
        try:
            with open(path, encoding="utf8") as f:
                content = f.read()
            assert content == "no newline"
        finally:
            os.unlink(path)

    def test_dump_to_file_returns_path_string(self) -> None:
        path = dump_to_file("content\n")
        try:
            assert isinstance(path, str)
            assert os.path.exists(path)
        finally:
            os.unlink(path)

    def test_dump_to_file_prefix_and_suffix(self) -> None:
        path = dump_to_file("data\n")
        try:
            basename = os.path.basename(path)
            assert basename.startswith("blk_")
            assert basename.endswith(".log")
        finally:
            os.unlink(path)


class TestIpynbDiff:
    def _make_notebook(self, cells: list) -> str:
        nb = {"cells": cells}
        return json.dumps(nb)

    def test_ipynb_diff_no_change(self) -> None:
        cell = {"cell_type": "code", "source": ["x = 1\n"]}
        nb = self._make_notebook([cell])
        result = ipynb_diff(nb, nb, "nb_a", "nb_b")
        assert result == ""

    def test_ipynb_diff_with_change(self) -> None:
        cell_a = {"cell_type": "code", "source": ["x = 1\n"]}
        cell_b = {"cell_type": "code", "source": ["x = 2\n"]}
        nb_a = self._make_notebook([cell_a])
        nb_b = self._make_notebook([cell_b])
        result = ipynb_diff(nb_a, nb_b, "nb_a", "nb_b")
        assert "nb_a:cell_0" in result
        assert "nb_b:cell_0" in result

    def test_ipynb_diff_ignores_markdown_cells(self) -> None:
        cell_code = {"cell_type": "code", "source": ["x = 1\n"]}
        cell_md = {"cell_type": "markdown", "source": ["# Title"]}
        nb_a = self._make_notebook([cell_code, cell_md])
        # change markdown cell only
        cell_md2 = {"cell_type": "markdown", "source": ["# Changed Title"]}
        nb_b = self._make_notebook([cell_code, cell_md2])
        result = ipynb_diff(nb_a, nb_b, "nb_a", "nb_b")
        # No diff since only markdown changed
        assert result == ""
