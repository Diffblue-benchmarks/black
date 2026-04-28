"""Tests for StringSplitter._normalize_f_string."""

import pytest

from black.trans import StringSplitter


@pytest.fixture
def splitter() -> StringSplitter:
    return StringSplitter(line_length=88, normalize_strings=True)


class TestNormalizeFString:
    def test_f_string_no_expr_strips_f_prefix(self, splitter: StringSplitter) -> None:
        # f-string with no f-expressions: 'f' prefix stripped, string returned as-is
        result = splitter._normalize_f_string('f"hello"', "f")
        assert result == '"hello"'

    def test_f_string_no_expr_double_braces_normalized(
        self, splitter: StringSplitter
    ) -> None:
        # Double braces {{ and }} should be normalized to { and }
        result = splitter._normalize_f_string('f"{{hello}}"', "f")
        assert result == '"{hello}"'

    def test_f_string_no_expr_only_opening_double_brace(
        self, splitter: StringSplitter
    ) -> None:
        # Only {{ present — should become {
        result = splitter._normalize_f_string('f"{{world"', "f")
        assert result == '"{world"'

    def test_f_string_no_expr_only_closing_double_brace(
        self, splitter: StringSplitter
    ) -> None:
        # Only }} present — should become }
        result = splitter._normalize_f_string('f"world}}"', "f")
        assert result == '"world}"'

    def test_f_string_with_expr_returns_unchanged(
        self, splitter: StringSplitter
    ) -> None:
        # f-string containing an expression: returned unchanged
        result = splitter._normalize_f_string('f"{x}"', "f")
        assert result == 'f"{x}"'

    def test_non_f_string_returns_unchanged(self, splitter: StringSplitter) -> None:
        # Regular string (no 'f' in prefix): returned unchanged via else branch
        result = splitter._normalize_f_string('"hello"', "")
        assert result == '"hello"'

    def test_rb_prefix_no_f_returns_unchanged(self, splitter: StringSplitter) -> None:
        # Prefix without 'f': else branch taken, string returned unchanged
        result = splitter._normalize_f_string('r"hello"', "r")
        assert result == 'r"hello"'

    def test_rf_string_no_expr_strips_f_prefix(self, splitter: StringSplitter) -> None:
        # rf-string with no expressions: 'f' stripped, 'r' prefix remains
        result = splitter._normalize_f_string('rf"hello"', "rf")
        assert result == 'r"hello"'

    def test_f_string_single_quotes_no_expr(self, splitter: StringSplitter) -> None:
        # Single-quoted f-string with no expressions
        result = splitter._normalize_f_string("f'hello'", "f")
        assert result == "'hello'"

    def test_f_string_with_expr_and_double_braces_returns_unchanged(
        self, splitter: StringSplitter
    ) -> None:
        # f-string with both an expression and double braces: returned unchanged
        result = splitter._normalize_f_string('f"{{literal}} {value}"', "f")
        assert result == 'f"{{literal}} {value}"'
