"""Unit tests for black.numerics module."""
import pytest
from unittest.mock import MagicMock

from black.numerics import (
    format_hex,
    format_scientific_notation,
    format_complex_number,
    format_float_or_int_string,
    normalize_numeric_literal,
)


def make_leaf(value: str):
    leaf = MagicMock()
    leaf.value = value
    return leaf


def test_format_hex_uppercase():
    assert format_hex("0x12b3") == "0x12B3"


def test_format_hex_already_uppercase():
    assert format_hex("0xABCD") == "0xABCD"


def test_format_hex_mixed_case():
    assert format_hex("0xDeAdBeEf") == "0xDEADBEEF"


def test_format_scientific_notation_positive_exponent():
    assert format_scientific_notation("1e+10") == "1e10"


def test_format_scientific_notation_negative_exponent():
    assert format_scientific_notation("1e-10") == "1e-10"


def test_format_scientific_notation_no_sign():
    assert format_scientific_notation("1e10") == "1e10"


def test_format_scientific_notation_float_before():
    assert format_scientific_notation("1.5e+3") == "1.5e3"


def test_format_scientific_notation_leading_dot():
    assert format_scientific_notation(".5e2") == "0.5e2"


def test_format_complex_number_integer():
    assert format_complex_number("10j") == "10j"


def test_format_complex_number_float():
    assert format_complex_number("1.5j") == "1.5j"


def test_format_complex_number_leading_dot():
    assert format_complex_number(".5j") == "0.5j"


def test_format_float_or_int_string_no_dot():
    assert format_float_or_int_string("42") == "42"


def test_format_float_or_int_string_trailing_dot():
    assert format_float_or_int_string("1.") == "1.0"


def test_format_float_or_int_string_leading_dot():
    assert format_float_or_int_string(".5") == "0.5"


def test_format_float_or_int_string_normal_float():
    assert format_float_or_int_string("1.5") == "1.5"


def test_normalize_numeric_literal_octal():
    leaf = make_leaf("0o17")
    normalize_numeric_literal(leaf)
    assert leaf.value == "0o17"


def test_normalize_numeric_literal_binary():
    leaf = make_leaf("0b1010")
    normalize_numeric_literal(leaf)
    assert leaf.value == "0b1010"


def test_normalize_numeric_literal_hex():
    leaf = make_leaf("0xdeadbeef")
    normalize_numeric_literal(leaf)
    assert leaf.value == "0xDEADBEEF"


def test_normalize_numeric_literal_scientific():
    leaf = make_leaf("1E+10")
    normalize_numeric_literal(leaf)
    assert leaf.value == "1e10"


def test_normalize_numeric_literal_complex():
    leaf = make_leaf(".5J")
    normalize_numeric_literal(leaf)
    assert leaf.value == "0.5j"


def test_normalize_numeric_literal_float():
    leaf = make_leaf("1.")
    normalize_numeric_literal(leaf)
    assert leaf.value == "1.0"


def test_normalize_numeric_literal_int():
    leaf = make_leaf("42")
    normalize_numeric_literal(leaf)
    assert leaf.value == "42"
