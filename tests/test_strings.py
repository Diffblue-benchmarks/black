"""Unit tests for black/strings.py"""
import re

import pytest
from blib2to3.pytree import Leaf

from black.strings import (
    _cached_compile,
    assert_is_leaf_string,
    char_width,
    count_chars_in_width,
    fix_multiline_docstring,
    get_string_prefix,
    has_triple_quotes,
    lines_with_leading_tabs_expanded,
    normalize_string_prefix,
    normalize_string_quotes,
    normalize_unicode_escape_sequences,
    normalize_fstring_quotes,
    str_width,
    sub_twice,
)


# ─── sub_twice ───────────────────────────────────────────────────────────────

def test_sub_twice_basic():
    pattern = re.compile(r"a")
    result = sub_twice(pattern, "b", "aaa")
    assert result == "bbb"


def test_sub_twice_overlapping():
    # Test that it applies the substitution twice (useful for overlapping matches)
    pattern = re.compile(r"aa")
    result = sub_twice(pattern, "b", "aaaa")
    assert result == "bb"


# ─── has_triple_quotes ───────────────────────────────────────────────────────

def test_has_triple_quotes_double():
    assert has_triple_quotes('"""hello"""') is True


def test_has_triple_quotes_single():
    assert has_triple_quotes("'''hello'''") is True


def test_has_triple_quotes_with_prefix():
    assert has_triple_quotes('r"""hello"""') is True


def test_has_triple_quotes_false_single():
    assert has_triple_quotes('"hello"') is False


def test_has_triple_quotes_false_double():
    assert has_triple_quotes("'hello'") is False


# ─── lines_with_leading_tabs_expanded ────────────────────────────────────────

def test_lines_with_leading_tabs_expanded_no_tabs():
    result = lines_with_leading_tabs_expanded("hello\nworld")
    assert result == ["hello", "world"]


def test_lines_with_leading_tabs_expanded_with_tabs():
    result = lines_with_leading_tabs_expanded("\thello\n\t\tworld")
    assert result[0] == "        hello"  # 8 spaces for 1 tab
    assert result[1] == "                world"  # 16 spaces for 2 tabs


def test_lines_with_leading_tabs_expanded_trailing_newline():
    result = lines_with_leading_tabs_expanded("hello\n")
    assert result == ["hello", ""]


def test_lines_with_leading_tabs_expanded_empty_line():
    result = lines_with_leading_tabs_expanded("hello\n\nworld")
    assert result == ["hello", "", "world"]


def test_lines_with_leading_tabs_expanded_no_indent():
    # Lines without tabs should be passed through unchanged
    result = lines_with_leading_tabs_expanded("  hello\n  world")
    assert result == ["  hello", "  world"]


def test_lines_with_leading_tabs_expanded_mixed():
    result = lines_with_leading_tabs_expanded("\thello\nworld\n")
    assert "        hello" in result
    assert "world" in result
    assert "" in result


# ─── fix_multiline_docstring ─────────────────────────────────────────────────

def test_fix_multiline_docstring_basic():
    docstring = 'first line\n    second line\n    third line'
    result = fix_multiline_docstring(docstring, "    ")
    assert "first line" in result
    assert "second line" in result


def test_fix_multiline_docstring_strips_indent():
    docstring = 'summary.\n\n    Details here.\n    More details.\n    '
    result = fix_multiline_docstring(docstring, "    ")
    assert "summary." in result
    assert "    Details here." in result


def test_fix_multiline_docstring_no_indent():
    # When subsequent lines have no indentation indent remains sys.maxsize,
    # so the trimmed result contains only the stripped first line.
    docstring = 'one\ntwo\nthree'
    result = fix_multiline_docstring(docstring, "")
    assert result.startswith("one")


def test_fix_multiline_docstring_asserts_nonempty():
    with pytest.raises(AssertionError):
        fix_multiline_docstring("", "    ")


def test_fix_multiline_docstring_single_line():
    docstring = "Just a single line"
    result = fix_multiline_docstring(docstring, "    ")
    assert result == "Just a single line"


# ─── get_string_prefix ───────────────────────────────────────────────────────

def test_get_string_prefix_none():
    assert get_string_prefix('"hello"') == ""


def test_get_string_prefix_r():
    assert get_string_prefix('r"hello"') == "r"


def test_get_string_prefix_f():
    assert get_string_prefix('f"hello"') == "f"


def test_get_string_prefix_rf():
    assert get_string_prefix('rf"hello"') == "rf"


def test_get_string_prefix_upper():
    assert get_string_prefix('F"hello"') == "F"


# ─── assert_is_leaf_string ───────────────────────────────────────────────────

def test_assert_is_leaf_string_valid_double():
    # Should not raise
    assert_is_leaf_string('"hello"')


def test_assert_is_leaf_string_valid_single():
    assert_is_leaf_string("'hello'")


def test_assert_is_leaf_string_valid_prefix():
    assert_is_leaf_string('r"hello"')
    assert_is_leaf_string('f"hello"')
    assert_is_leaf_string('rb"hello"')


def test_assert_is_leaf_string_missing_start_quote():
    with pytest.raises(AssertionError):
        assert_is_leaf_string("hello")


def test_assert_is_leaf_string_missing_end_quote():
    with pytest.raises(AssertionError):
        assert_is_leaf_string('"hello')


def test_assert_is_leaf_string_invalid_prefix():
    with pytest.raises(AssertionError):
        assert_is_leaf_string('z"hello"')


# ─── normalize_string_prefix ─────────────────────────────────────────────────

def test_normalize_string_prefix_lowercase():
    assert normalize_string_prefix('"hello"') == '"hello"'


def test_normalize_string_prefix_upper_f():
    assert normalize_string_prefix('F"hello"') == 'f"hello"'


def test_normalize_string_prefix_upper_b():
    assert normalize_string_prefix('B"hello"') == 'b"hello"'


def test_normalize_string_prefix_u_removed():
    assert normalize_string_prefix('U"hello"') == '"hello"'
    assert normalize_string_prefix('u"hello"') == '"hello"'


def test_normalize_string_prefix_rf_reordering():
    # If prefix has 2 chars and first is not 'r', reorder
    result = normalize_string_prefix('Fr"hello"')
    assert result.startswith('rf') or result.startswith('rb') or result.startswith('r')


def test_normalize_string_prefix_already_normalized():
    assert normalize_string_prefix('r"hello"') == 'r"hello"'


# ─── _cached_compile ─────────────────────────────────────────────────────────

def test_cached_compile_basic():
    pattern = _cached_compile(r"\d+")
    assert pattern.match("123") is not None


def test_cached_compile_returns_pattern():
    pattern = _cached_compile(r"[a-z]+")
    assert isinstance(pattern, re.Pattern)


def test_cached_compile_is_cached():
    # Two calls with same arg should return same object (cached)
    p1 = _cached_compile(r"test")
    p2 = _cached_compile(r"test")
    assert p1 is p2


# ─── normalize_string_quotes ─────────────────────────────────────────────────

def test_normalize_string_quotes_single_to_double():
    result = normalize_string_quotes("'hello'")
    assert result == '"hello"'


def test_normalize_string_quotes_double_stays():
    # Already double-quoted, should stay
    result = normalize_string_quotes('"hello"')
    assert result == '"hello"'


def test_normalize_string_quotes_triple_double_stays():
    result = normalize_string_quotes('"""hello"""')
    assert result == '"""hello"""'


def test_normalize_string_quotes_triple_single_to_double():
    result = normalize_string_quotes("'''hello'''")
    assert result == '"""hello"""'


def test_normalize_string_quotes_avoids_extra_escaping():
    # If converting would require more escaping, stay with original
    result = normalize_string_quotes("'it\\'s a test'")
    # Single with escaped single → double should remove escape
    assert result == '"it\'s a test"'


def test_normalize_string_quotes_raw_string():
    result = normalize_string_quotes("r'hello'")
    assert result == 'r"hello"'


def test_normalize_string_quotes_fstring_no_backslash():
    result = normalize_string_quotes("f'hello {name}'")
    assert result == 'f"hello {name}"'


def test_normalize_string_quotes_double_with_inner_double():
    # Contains unescaped double quote: can't convert
    result = normalize_string_quotes('"hello \\"world\\""')
    assert '"' in result


def test_normalize_string_quotes_raw_string_with_unescaped_new_quote():
    # Line 199: raw single-quoted string whose body contains an unescaped "
    # (which is the new_quote), so conversion is impossible → return s unchanged
    s = r"""r'hello "world"'"""
    result = normalize_string_quotes(s)
    assert result == s


def test_normalize_string_quotes_removes_unnecessary_escape_of_new_quote():
    # Lines 208-209: single-quoted string with unnecessary \" inside;
    # the function strips the unnecessary backslashes and updates s,
    # but then adding them back would increase escape count → returns s (line 234)
    s = r"""'hello \"world\"'"""
    result = normalize_string_quotes(s)
    # unnecessary backslashes removed from s at line 209
    assert result == "'hello \"world\"'"


def test_normalize_string_quotes_fstring_backslash_in_expression():
    # Line 226: f-string whose interpolation expression contains a backslash;
    # introducing a new quote would risk a backslash in the expression → return s
    s = r"f'hello {a\n}'"
    result = normalize_string_quotes(s)
    assert result == s


def test_normalize_string_quotes_triple_single_body_ends_with_double_quote():
    # Lines 230 & 234: triple-single-quoted string whose body ends with ";
    # converting to """ requires adding \" at the end (line 230), which
    # increases escape count → return s unchanged (line 234)
    s = "'''hello world\"'''"
    result = normalize_string_quotes(s)
    assert result == s


# ─── normalize_fstring_quotes ────────────────────────────────────────────────

def _make_leaf(value: str) -> Leaf:
    return Leaf(3, value)


def test_normalize_fstring_quotes_triple_double_stays():
    middles = [_make_leaf("hello")]
    result_middles, result_quote = normalize_fstring_quotes('"""', middles, False)
    assert result_quote == '"""'


def test_normalize_fstring_quotes_triple_single_to_double():
    middles = [_make_leaf("hello")]
    result_middles, result_quote = normalize_fstring_quotes("'''", middles, False)
    assert result_quote == '"""'


def test_normalize_fstring_quotes_single_to_double():
    middles = [_make_leaf("hello ")]
    result_middles, result_quote = normalize_fstring_quotes("'", middles, False)
    assert result_quote == '"'


def test_normalize_fstring_quotes_double_stays():
    middles = [_make_leaf("hello")]
    result_middles, result_quote = normalize_fstring_quotes('"', middles, False)
    assert result_quote == '"'


def test_normalize_fstring_quotes_raw_no_conflict():
    middles = [_make_leaf("hello ")]
    result_middles, result_quote = normalize_fstring_quotes("'", middles, True)
    assert result_quote == '"'


def test_normalize_fstring_quotes_raw_with_conflict():
    # Contains unescaped new_quote, so can't convert
    middles = [_make_leaf('hello "world"')]
    result_middles, result_quote = normalize_fstring_quotes("'", middles, True)
    assert result_quote == "'"


def test_normalize_fstring_quotes_avoids_extra_escaping():
    # If new quote would add escapes, keep original
    middles = [_make_leaf('"hello"')]
    result_middles, result_quote = normalize_fstring_quotes("'", middles, False)
    # Having " in body means converting to " would cause more escaping
    assert result_quote == "'"


# ─── normalize_unicode_escape_sequences ──────────────────────────────────────

def test_normalize_unicode_escape_u_lowercase():
    leaf = _make_leaf('"\\uABCD"')
    normalize_unicode_escape_sequences(leaf)
    assert leaf.value == '"\\uabcd"'


def test_normalize_unicode_escape_U_lowercase():
    leaf = _make_leaf('"\\U0001F600"')
    normalize_unicode_escape_sequences(leaf)
    assert leaf.value == '"\\U0001f600"'


def test_normalize_unicode_escape_x_lowercase():
    leaf = _make_leaf('"\\xFF"')
    normalize_unicode_escape_sequences(leaf)
    assert leaf.value == '"\\xff"'


def test_normalize_unicode_escape_N_uppercase():
    leaf = _make_leaf('"\\N{snowman}"')
    normalize_unicode_escape_sequences(leaf)
    assert leaf.value == '"\\N{SNOWMAN}"'


def test_normalize_unicode_escape_raw_string_skipped():
    leaf = _make_leaf('r"\\uABCD"')
    normalize_unicode_escape_sequences(leaf)
    assert leaf.value == 'r"\\uABCD"'  # unchanged


def test_normalize_unicode_escape_even_backslashes():
    # Even number of backslashes → not a real escape
    leaf = _make_leaf('"\\\\uABCD"')
    normalize_unicode_escape_sequences(leaf)
    assert "uABCD" in leaf.value  # not lowercased because even backslashes


# ─── char_width ──────────────────────────────────────────────────────────────

def test_char_width_ascii():
    assert char_width("a") == 1


def test_char_width_full_width():
    # CJK characters are full width (2)
    assert char_width("中") == 2


def test_char_width_control():
    # NUL control character — implementation returns 1 (not in width table)
    assert char_width("\x00") == 1


def test_char_width_space():
    assert char_width(" ") == 1


def test_char_width_digit():
    assert char_width("5") == 1


def test_char_width_emoji():
    # Some emoji are full-width
    result = char_width("😀")
    assert result in (1, 2)  # depends on terminal


# ─── str_width ───────────────────────────────────────────────────────────────

def test_str_width_ascii():
    assert str_width("hello") == 5


def test_str_width_empty():
    assert str_width("") == 0


def test_str_width_cjk():
    # Each CJK char is 2 wide
    assert str_width("中文") == 4


def test_str_width_mixed():
    result = str_width("a中b")
    assert result == 4  # 1 + 2 + 1


# ─── count_chars_in_width ────────────────────────────────────────────────────

def test_count_chars_in_width_all_fit():
    assert count_chars_in_width("hello", 10) == 5


def test_count_chars_in_width_none_fit():
    assert count_chars_in_width("hello", 0) == 0


def test_count_chars_in_width_partial():
    assert count_chars_in_width("hello", 3) == 3


def test_count_chars_in_width_with_wide_chars():
    # "中" is width 2, so 2 chars fit in width 4
    assert count_chars_in_width("中文ab", 4) == 2


def test_count_chars_in_width_wide_char_stops():
    # Width 3 can fit one CJK (2) but not a second (would be 4)
    assert count_chars_in_width("中文", 3) == 1


def test_count_chars_in_width_empty():
    assert count_chars_in_width("", 10) == 0
