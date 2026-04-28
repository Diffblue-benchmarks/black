"""Unit tests for black/comments.py."""
import pytest
from blib2to3.pgen2 import token
from blib2to3.pytree import Leaf, Node

from black.comments import (
    FMT_OFF,
    FMT_ON,
    FMT_SKIP,
    ProtoComment,
    _find_compound_statement_context,
    _get_compound_statement_header,
    _is_valid_standalone_fmt_comment,
    _should_keep_compound_statement_inline,
    _should_process_fmt_comment,
    children_contains_fmt_on,
    contains_fmt_directive,
    contains_pragma_comment,
    generate_comments,
    is_fmt_on,
    list_comments,
    make_comment,
    normalize_fmt_off,
    normalize_trailing_prefix,
)
from black.mode import Mode
from black.nodes import CLOSING_BRACKETS, STANDALONE_COMMENT, syms


@pytest.fixture
def mode() -> Mode:
    return Mode()


# ---------------------------------------------------------------------------
# contains_fmt_directive
# ---------------------------------------------------------------------------


def test_contains_fmt_directive_fmt_off(mode: Mode) -> None:
    assert contains_fmt_directive("# fmt: off") is True


def test_contains_fmt_directive_fmt_off_nospace(mode: Mode) -> None:
    assert contains_fmt_directive("# fmt:off") is True


def test_contains_fmt_directive_fmt_on(mode: Mode) -> None:
    assert contains_fmt_directive("# fmt: on", FMT_ON) is True


def test_contains_fmt_directive_fmt_skip(mode: Mode) -> None:
    assert contains_fmt_directive("# fmt: skip", FMT_SKIP) is True


def test_contains_fmt_directive_yapf_disable(mode: Mode) -> None:
    assert contains_fmt_directive("# yapf: disable", FMT_OFF) is True


def test_contains_fmt_directive_not_present(mode: Mode) -> None:
    assert contains_fmt_directive("# regular comment") is False


def test_contains_fmt_directive_inline_with_code(mode: Mode) -> None:
    # Multiple comments separated by #
    assert contains_fmt_directive("# some code # fmt: off") is True


def test_contains_fmt_directive_semicolon_separated(mode: Mode) -> None:
    # Semicolon separated
    assert contains_fmt_directive("# fmt: off; some other comment") is True


def test_contains_fmt_directive_custom_directives(mode: Mode) -> None:
    # Only looking for FMT_ON, not FMT_OFF
    assert contains_fmt_directive("# fmt: off", FMT_ON) is False


# ---------------------------------------------------------------------------
# make_comment
# ---------------------------------------------------------------------------


def test_make_comment_empty(mode: Mode) -> None:
    assert make_comment("", mode) == "#"


def test_make_comment_empty_after_rstrip(mode: Mode) -> None:
    assert make_comment("   ", mode) == "#"


def test_make_comment_simple(mode: Mode) -> None:
    assert make_comment("# hello", mode) == "# hello"


def test_make_comment_no_space(mode: Mode) -> None:
    # Should add space after #
    assert make_comment("#hello", mode) == "# hello"


def test_make_comment_double_hash(mode: Mode) -> None:
    # ## is an exception - no space added
    result = make_comment("##", mode)
    assert result.startswith("#")


def test_make_comment_exclamation(mode: Mode) -> None:
    # #! is an exception
    result = make_comment("#!", mode)
    assert result == "#!"


def test_make_comment_hash_colon(mode: Mode) -> None:
    # #: is an exception
    result = make_comment("#:", mode)
    assert result == "#:"


def test_make_comment_trailing_whitespace(mode: Mode) -> None:
    result = make_comment("# hello   ", mode)
    assert result == "# hello"


def test_make_comment_fmt_directive_preserved(mode: Mode) -> None:
    # fmt directives should be preserved exactly
    result = make_comment("# fmt: off", mode)
    assert result == "# fmt: off"


def test_make_comment_fmt_skip_preserved(mode: Mode) -> None:
    result = make_comment("#no space # fmt: skip", mode)
    assert result == "#no space # fmt: skip"


def test_make_comment_without_hash_prefix(mode: Mode) -> None:
    # No hash - one should be provided
    result = make_comment("hello", mode)
    assert result == "# hello"


# ---------------------------------------------------------------------------
# list_comments
# ---------------------------------------------------------------------------


def test_list_comments_empty(mode: Mode) -> None:
    result = list_comments("", is_endmarker=False, mode=mode)
    assert result == []


def test_list_comments_no_hash(mode: Mode) -> None:
    result = list_comments("   \n   \n", is_endmarker=False, mode=mode)
    assert result == []


def test_list_comments_simple_trailing(mode: Mode) -> None:
    # First line comment is a trailing comment (not standalone)
    result = list_comments("# comment\n", is_endmarker=False, mode=mode)
    assert len(result) == 1
    assert result[0].type == token.COMMENT
    assert result[0].value == "# comment"


def test_list_comments_standalone(mode: Mode) -> None:
    # Comment after a newline is standalone
    result = list_comments("\n# comment\n", is_endmarker=False, mode=mode)
    assert len(result) == 1
    assert result[0].type == STANDALONE_COMMENT
    assert result[0].value == "# comment"


def test_list_comments_form_feed(mode: Mode) -> None:
    result = list_comments("\f\n# comment\n", is_endmarker=False, mode=mode)
    assert len(result) == 1
    assert result[0].form_feed is True


def test_list_comments_endmarker(mode: Mode) -> None:
    # For endmarker, all comments are standalone
    result = list_comments("# comment\n", is_endmarker=True, mode=mode)
    assert len(result) == 1
    assert result[0].type == STANDALONE_COMMENT


def test_list_comments_multiple(mode: Mode) -> None:
    prefix = "\n# first\n# second\n"
    result = list_comments(prefix, is_endmarker=False, mode=mode)
    assert len(result) == 2


def test_list_comments_fmt_off(mode: Mode) -> None:
    result = list_comments("# fmt: off\n", is_endmarker=False, mode=mode)
    assert len(result) == 1
    assert result[0].value == "# fmt: off"


def test_list_comments_newlines_count(mode: Mode) -> None:
    # newlines before a comment are counted
    result = list_comments("\n\n\n# comment\n", is_endmarker=False, mode=mode)
    assert len(result) == 1
    assert result[0].newlines == 3


# ---------------------------------------------------------------------------
# normalize_trailing_prefix
# ---------------------------------------------------------------------------


def test_normalize_trailing_prefix_no_remainder(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# comment\n")
    # "# comment\n" is 10 chars; consuming 9 leaves "\n"
    normalize_trailing_prefix(leaf, 9)
    # nl_count of "\n" is 1, make_simple_prefix(1, False) = "\n"
    assert leaf.prefix == "\n"


def test_normalize_trailing_prefix_full_consumed(mode: Mode) -> None:
    prefix = "# comment\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    normalize_trailing_prefix(leaf, len(prefix))
    assert leaf.prefix == ""


def test_normalize_trailing_prefix_backslash(mode: Mode) -> None:
    # If remainder contains backslash, prefix should be set to empty string
    leaf = Leaf(token.NAME, "x", prefix="some\\\nstuff")
    normalize_trailing_prefix(leaf, 0)
    assert leaf.prefix == ""


def test_normalize_trailing_prefix_newlines(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# cmt\n\n\n")
    normalize_trailing_prefix(leaf, 6)  # consume '# cmt\n'
    assert leaf.prefix == "\n\n"


# ---------------------------------------------------------------------------
# generate_comments
# ---------------------------------------------------------------------------


def test_generate_comments_no_comment(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="  ")
    result = list(generate_comments(leaf, mode))
    assert result == []


def test_generate_comments_single_comment(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# hello\n")
    result = list(generate_comments(leaf, mode))
    assert len(result) == 1
    assert result[0].value == "# hello"
    assert result[0].type == token.COMMENT


def test_generate_comments_standalone_comment(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="\n# standalone\n")
    result = list(generate_comments(leaf, mode))
    assert len(result) == 1
    assert result[0].type == STANDALONE_COMMENT


def test_generate_comments_normalizes_prefix(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# cmt\n")
    list(generate_comments(leaf, mode))
    # After generating comments, prefix should be normalized
    assert "\\" not in leaf.prefix


# ---------------------------------------------------------------------------
# contains_pragma_comment
# ---------------------------------------------------------------------------


def test_contains_pragma_comment_type_ignore(mode: Mode) -> None:
    leaf = Leaf(token.COMMENT, "# type: ignore")
    assert contains_pragma_comment([leaf]) is True


def test_contains_pragma_comment_noqa(mode: Mode) -> None:
    leaf = Leaf(token.COMMENT, "# noqa: E501")
    assert contains_pragma_comment([leaf]) is True


def test_contains_pragma_comment_pylint(mode: Mode) -> None:
    leaf = Leaf(token.COMMENT, "# pylint: disable=something")
    assert contains_pragma_comment([leaf]) is True


def test_contains_pragma_comment_regular(mode: Mode) -> None:
    leaf = Leaf(token.COMMENT, "# just a comment")
    assert contains_pragma_comment([leaf]) is False


def test_contains_pragma_comment_empty_list(mode: Mode) -> None:
    assert contains_pragma_comment([]) is False


def test_contains_pragma_comment_mixed(mode: Mode) -> None:
    leaf1 = Leaf(token.COMMENT, "# regular comment")
    leaf2 = Leaf(token.COMMENT, "# type: ignore")
    assert contains_pragma_comment([leaf1, leaf2]) is True


# ---------------------------------------------------------------------------
# is_fmt_on
# ---------------------------------------------------------------------------


def test_is_fmt_on_with_fmt_off(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# fmt: off\n")
    assert is_fmt_on(leaf, mode=mode) is False


def test_is_fmt_on_with_fmt_on(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# fmt: on\n")
    assert is_fmt_on(leaf, mode=mode) is True


def test_is_fmt_on_with_both(mode: Mode) -> None:
    # Last directive wins
    leaf = Leaf(token.NAME, "x", prefix="# fmt: off\n# fmt: on\n")
    assert is_fmt_on(leaf, mode=mode) is True


def test_is_fmt_on_no_directive(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# regular comment\n")
    assert is_fmt_on(leaf, mode=mode) is False


def test_is_fmt_on_with_fmt_off_then_on_then_off(mode: Mode) -> None:
    leaf = Leaf(token.NAME, "x", prefix="# fmt: off\n# fmt: on\n# fmt: off\n")
    assert is_fmt_on(leaf, mode=mode) is False


# ---------------------------------------------------------------------------
# children_contains_fmt_on
# ---------------------------------------------------------------------------


def test_children_contains_fmt_on_empty_node(mode: Mode) -> None:
    # A leaf with no children
    leaf = Leaf(token.NAME, "x", prefix="")
    assert children_contains_fmt_on(leaf, mode=mode) is False


def test_children_contains_fmt_on_with_fmt_on_child(mode: Mode) -> None:
    child = Leaf(token.NAME, "y", prefix="# fmt: on\n")
    parent = Node(syms.simple_stmt, [child])
    assert children_contains_fmt_on(parent, mode=mode) is True


def test_children_contains_fmt_on_without_fmt(mode: Mode) -> None:
    child = Leaf(token.NAME, "y", prefix="# regular\n")
    parent = Node(syms.simple_stmt, [child])
    assert children_contains_fmt_on(parent, mode=mode) is False


# ---------------------------------------------------------------------------
# _should_process_fmt_comment
# ---------------------------------------------------------------------------


def test_should_process_fmt_comment_fmt_off(mode: Mode) -> None:
    comment = ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.NAME, "x")
    should_process, is_fmt_off, is_fmt_skip = _should_process_fmt_comment(
        comment, leaf
    )
    assert should_process is True
    assert is_fmt_off is True
    assert is_fmt_skip is False


def test_should_process_fmt_comment_fmt_skip(mode: Mode) -> None:
    comment = ProtoComment(
        type=token.COMMENT,
        value="# fmt: skip",
        newlines=0,
        consumed=11,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.NAME, "x")
    should_process, is_fmt_off, is_fmt_skip = _should_process_fmt_comment(
        comment, leaf
    )
    assert should_process is True
    assert is_fmt_off is False
    assert is_fmt_skip is True


def test_should_process_fmt_comment_regular(mode: Mode) -> None:
    comment = ProtoComment(
        type=token.COMMENT,
        value="# regular comment",
        newlines=0,
        consumed=17,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.NAME, "x")
    should_process, is_fmt_off, is_fmt_skip = _should_process_fmt_comment(
        comment, leaf
    )
    assert should_process is False
    assert is_fmt_off is False
    assert is_fmt_skip is False


def test_should_process_fmt_comment_fmt_off_before_closing_bracket(mode: Mode) -> None:
    # fmt: off before a closing bracket is invalid
    comment = ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.RPAR, ")")
    should_process, is_fmt_off, is_fmt_skip = _should_process_fmt_comment(
        comment, leaf
    )
    assert should_process is False


# ---------------------------------------------------------------------------
# _is_valid_standalone_fmt_comment
# ---------------------------------------------------------------------------


def test_is_valid_standalone_fmt_comment_standalone_type(mode: Mode) -> None:
    comment = ProtoComment(
        type=STANDALONE_COMMENT,
        value="# fmt: off",
        newlines=1,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.NAME, "x")
    assert _is_valid_standalone_fmt_comment(comment, leaf, True, False) is True


def test_is_valid_standalone_fmt_comment_no_prev(mode: Mode) -> None:
    # If no previous leaf, it's standalone
    comment = ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )
    leaf = Leaf(token.NAME, "x")
    # No parent, so no preceding_leaf
    assert _is_valid_standalone_fmt_comment(comment, leaf, True, False) is True


# ---------------------------------------------------------------------------
# normalize_fmt_off (integration-level)
# ---------------------------------------------------------------------------


def test_normalize_fmt_off_via_black_format() -> None:
    """Integration test: black.format_str exercises normalize_fmt_off."""
    import black

    mode = black.Mode()
    src = "x = 1  # fmt: off\ny = 2\nz = 3  # fmt: on\na = 4\n"
    result = black.format_str(src, mode=mode)
    # The fmt:off/on region should be preserved
    assert "# fmt: off" in result
    assert "# fmt: on" in result


def test_normalize_fmt_off_preserves_content() -> None:
    """fmt:off block content is preserved exactly."""
    import black

    mode = black.Mode()
    src = "# fmt: off\nx=1\ny=2\n# fmt: on\nz = 3\n"
    result = black.format_str(src, mode=mode)
    assert "x=1" in result
    assert "y=2" in result


def test_normalize_fmt_off_single_line_skip() -> None:
    """fmt: skip preserves the line."""
    import black

    mode = black.Mode()
    src = "x = 1+2  # fmt: skip\ny = 3 + 4\n"
    result = black.format_str(src, mode=mode)
    assert "x = 1+2" in result


# ---------------------------------------------------------------------------
# _find_compound_statement_context
# ---------------------------------------------------------------------------


def test_find_compound_statement_context_not_simple_stmt(mode: Mode) -> None:
    # A non-simple_stmt node should return None
    parent = Node(syms.suite, [Leaf(token.NAME, "x")])
    result = _find_compound_statement_context(parent)
    assert result is None


# ---------------------------------------------------------------------------
# _should_keep_compound_statement_inline
# ---------------------------------------------------------------------------


def test_should_keep_compound_statement_inline_no_semicolons(mode: Mode) -> None:
    # A simple_stmt without semicolons
    leaf = Leaf(token.NAME, "x")
    stmt = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _should_keep_compound_statement_inline(stmt, stmt)
    assert result is False


# ---------------------------------------------------------------------------
# _get_compound_statement_header
# ---------------------------------------------------------------------------


def test_get_compound_statement_header_no_semicolons(mode: Mode) -> None:
    # Returns empty list if not inline
    leaf = Leaf(token.NAME, "x")
    stmt = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _get_compound_statement_header(stmt, stmt)
    assert result == []
