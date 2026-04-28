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
    _generate_ignored_nodes_from_fmt_skip,
    _get_compound_statement_header,
    _handle_comment_only_fmt_block,
    _is_valid_standalone_fmt_comment,
    _should_keep_compound_statement_inline,
    _should_process_fmt_comment,
    children_contains_fmt_on,
    contains_fmt_directive,
    contains_pragma_comment,
    convert_one_fmt_off_pair,
    generate_comments,
    generate_ignored_nodes,
    is_fmt_on,
    list_comments,
    make_comment,
    normalize_fmt_off,
    normalize_trailing_prefix,
)
from black import lib2to3_parse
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


# ---------------------------------------------------------------------------
# convert_one_fmt_off_pair
# ---------------------------------------------------------------------------


def test_convert_one_fmt_off_pair_comment_only_block_returns_true(
    mode: Mode,
) -> None:
    # A fmt:off/on block containing only comments (no code nodes) causes
    # generate_ignored_nodes to return empty. _handle_comment_only_fmt_block
    # finds both directives and returns True.
    # Covers lines 367 and 370 (comment-only path, return True).
    src = "# fmt: off\n# some content\n# fmt: on\nx = 1\n"
    tree = lib2to3_parse(src)
    result = convert_one_fmt_off_pair(tree, mode, [])
    assert result is True


def test_convert_one_fmt_off_pair_fmt_skip_not_first_comment_no_ignored_nodes(
    mode: Mode,
) -> None:
    # A fmt:skip comment preceded by a regular comment in the leaf prefix causes
    # _generate_ignored_nodes_from_fmt_skip to return empty (first prefix comment
    # does not match the fmt:skip comment).
    # Covers line 375 (not ignored_nodes and not is_fmt_off -> continue).
    src = "x = 1\n# regular comment\n# fmt: skip\ny = 2\n"
    tree = lib2to3_parse(src)
    result = convert_one_fmt_off_pair(tree, mode, [])
    assert result is False


def test_get_compound_statement_header_parent_is_none() -> None:
    # body_node has no parent → compound_stmt is None → return []  (lines 616-618)
    semi = Leaf(token.SEMI, ";")
    name1 = Leaf(token.NAME, "a")
    name2 = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n")
    # body_node is also simple_stmt_parent, has SEMI → _should_keep returns True
    stmt = Node(syms.simple_stmt, [name1, semi, name2, newline])
    # stmt.parent is None (no parent set)
    result = _get_compound_statement_header(stmt, stmt)
    assert result == []


def test_get_compound_statement_header_parent_not_compound() -> None:
    # compound_stmt.type not in _COMPOUND_STATEMENTS → return []  (lines 616-618)
    semi = Leaf(token.SEMI, ";")
    name1 = Leaf(token.NAME, "a")
    name2 = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n")
    stmt = Node(syms.simple_stmt, [name1, semi, name2, newline])
    # wrap in another simple_stmt (not a compound statement)
    Node(syms.simple_stmt, [stmt])
    result = _get_compound_statement_header(stmt, stmt)
    assert result == []


def test_get_compound_statement_header_leaf_header_nodes() -> None:
    # Collect Leaf header nodes from an if_stmt  (lines 621-627, 630)
    if_kw = Leaf(token.NAME, "if")
    cond = Leaf(token.NAME, "x")
    colon = Leaf(token.COLON, ":")
    semi = Leaf(token.SEMI, ";")
    name1 = Leaf(token.NAME, "a")
    name2 = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n")
    body = Node(syms.simple_stmt, [name1, semi, name2, newline])
    # Build if_stmt: [if, x, :, body]
    Node(syms.if_stmt, [if_kw, cond, colon, body])
    result = _get_compound_statement_header(body, body)
    assert if_kw in result
    assert cond in result
    assert colon in result
    assert body not in result


def test_get_compound_statement_header_node_children() -> None:
    # Node children before body_node → extended via child.leaves()  (lines 628-630)
    if_kw = Leaf(token.NAME, "if")
    cond_l = Leaf(token.NAME, "x")
    op = Leaf(token.EQEQUAL, "==")
    cond_r = Leaf(token.NAME, "y")
    # cond is a Node (non-Leaf child)
    cond_node = Node(syms.comparison, [cond_l, op, cond_r])
    colon = Leaf(token.COLON, ":")
    semi = Leaf(token.SEMI, ";")
    name1 = Leaf(token.NAME, "a")
    name2 = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n")
    body = Node(syms.simple_stmt, [name1, semi, name2, newline])
    Node(syms.if_stmt, [if_kw, cond_node, colon, body])
    result = _get_compound_statement_header(body, body)
    # cond_node's leaves should be included via child.leaves()
    assert cond_l in result
    assert op in result
    assert cond_r in result
    assert if_kw in result


def test_get_compound_statement_header_skips_newline_indent() -> None:
    # Leaf children of type NEWLINE/INDENT are skipped  (lines 625-627)
    if_kw = Leaf(token.NAME, "if")
    cond = Leaf(token.NAME, "x")
    skipped_nl = Leaf(token.NEWLINE, "\n")  # should be skipped
    skipped_indent = Leaf(token.INDENT, "    ")  # should be skipped
    colon = Leaf(token.COLON, ":")
    semi = Leaf(token.SEMI, ";")
    name1 = Leaf(token.NAME, "a")
    name2 = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n")
    body = Node(syms.simple_stmt, [name1, semi, name2, newline])
    # Insert skipped_nl and skipped_indent before body in the compound_stmt
    Node(syms.if_stmt, [if_kw, cond, colon, skipped_nl, skipped_indent, body])
    result = _get_compound_statement_header(body, body)
    assert skipped_nl not in result
    assert skipped_indent not in result
    assert if_kw in result


# ---------------------------------------------------------------------------
# _generate_ignored_nodes_from_fmt_skip
# ---------------------------------------------------------------------------


def test_generate_ignored_nodes_early_return_no_comments(mode: Mode) -> None:
    # Early return (line 644): leaf prefix has no comment → not comments → return
    newline = Leaf(token.NEWLINE, "\n", prefix="")
    Node(syms.simple_stmt, [Leaf(token.NAME, "x"), newline])
    proto = ProtoComment(
        type=token.COMMENT,
        value="# fmt: skip",
        newlines=0,
        consumed=12,
        form_feed=False,
        leading_whitespace="",
    )
    result = list(_generate_ignored_nodes_from_fmt_skip(newline, proto, mode))
    assert result == []


def test_generate_ignored_nodes_early_return_comment_mismatch(mode: Mode) -> None:
    # Early return (line 644): comment.value != comments[0].value → return
    newline = Leaf(token.NEWLINE, "\n", prefix="  # fmt: skip")
    Node(syms.simple_stmt, [Leaf(token.NAME, "x"), newline])
    # Pass a proto whose value does not match what's in the prefix
    proto = ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="  ",
    )
    result = list(_generate_ignored_nodes_from_fmt_skip(newline, proto, mode))
    assert result == []


def test_generate_ignored_nodes_prev_sibling_from_parent(mode: Mode) -> None:
    # Line 647: leaf.prev_sibling is None → prev_sibling set from parent.prev_sibling
    # Models: if x:  # fmt: skip (NEWLINE inside suite; suite.prev_sibling = COLON)
    from black import lib2to3_parse

    src = "if x:\n    pass\n"
    tree = lib2to3_parse(src)
    # Find the NEWLINE at the start of the suite and inject fmt: skip
    for leaf in tree.pre_order():
        if (
            leaf.type == token.NEWLINE
            and leaf.parent is not None
            and leaf.parent.type == syms.suite
            and leaf.prev_sibling is None
        ):
            leaf.prefix = "  # fmt: skip"
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            assert comments, "Expected comments in prefix"
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            # Should include if, x, : at minimum (traversal through suite.prev_sibling=COLON)
            result_types = [n.type for n in result if hasattr(n, "type")]
            assert token.COLON in result_types
            return
    pytest.fail("No matching NEWLINE leaf found in suite")


def test_generate_ignored_nodes_while_loop_traversal(mode: Mode) -> None:
    # Lines 680, 681, 689, 690, 724, 726, 727: while loop traversal
    # 'a; b  # fmt: skip' – multiple siblings cause while loop to execute
    from black import lib2to3_parse

    src = "a; b  # fmt: skip\n"
    tree = lib2to3_parse(src)
    for leaf in tree.pre_order():
        if hasattr(leaf, "prefix") and "# fmt: skip" in leaf.prefix:
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            result_values = [
                n.value for n in result if isinstance(n, Leaf) and hasattr(n, "value")
            ]
            assert "a" in result_values
            assert ";" in result_values
            return
    pytest.fail("No fmt: skip leaf found")


def test_generate_ignored_nodes_standalone_comment_break(mode: Mode) -> None:
    # Lines 693, 698: traversal stops when it encounters a STANDALONE_COMMENT
    # with the fmt_pass_converted_first_leaf attribute
    name_a = Leaf(token.NAME, "a")
    standalone = Leaf(STANDALONE_COMMENT, "# standalone")
    standalone.fmt_pass_converted_first_leaf = name_a  # type: ignore[attr-defined]
    name_b = Leaf(token.NAME, "b")
    newline = Leaf(token.NEWLINE, "\n", prefix="  # fmt: skip")
    Node(
        syms.simple_stmt, [name_a, Leaf(token.SEMI, ";"), standalone, name_b, newline]
    )
    comments = list_comments(newline.prefix, is_endmarker=False, mode=mode)
    result = list(_generate_ignored_nodes_from_fmt_skip(newline, comments[0], mode))
    # Only 'b' should be included; traversal stops at standalone
    assert len(result) == 1
    assert isinstance(result[0], Leaf)
    assert result[0].value == "b"


def test_generate_ignored_nodes_closing_bracket_atom(mode: Mode) -> None:
    # Lines 700, 705: CLOSING_BRACKET leaf inside an atom parent → promotes to atom
    from black import lib2to3_parse

    src = "(a + b); c  # fmt: skip\n"
    tree = lib2to3_parse(src)
    for leaf in tree.pre_order():
        if hasattr(leaf, "prefix") and "# fmt: skip" in leaf.prefix:
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            # atom (a + b) should appear as a node in result (promoted from RPAR)
            from blib2to3.pytree import Node as BNode

            has_atom = any(
                isinstance(n, BNode) and n.type == syms.atom for n in result
            )
            assert has_atom, f"Expected atom node in result, got: {result}"
            return
    pytest.fail("No fmt: skip leaf found")


def test_generate_ignored_nodes_indent_stop(mode: Mode) -> None:
    # Lines 707, 708, 709: traversal stops at INDENT node
    # 'if True:\n    a; b  # fmt: skip' – backward traversal hits INDENT
    from black import lib2to3_parse

    src = "if True:\n    a; b  # fmt: skip\n"
    tree = lib2to3_parse(src)
    for leaf in tree.pre_order():
        if hasattr(leaf, "prefix") and "# fmt: skip" in leaf.prefix:
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            result_values = [
                n.value for n in result if isinstance(n, Leaf) and hasattr(n, "value")
            ]
            # INDENT itself should not be in result (we break before inserting it)
            assert "if" in result_values
            assert "True" in result_values
            return
    pytest.fail("No fmt: skip leaf found")


def test_generate_ignored_nodes_dedent_stop(mode: Mode) -> None:
    # Lines 711, 712: traversal stops at DEDENT node
    # Statement after a class definition – backward traversal enters classdef and hits DEDENT
    from black import lib2to3_parse

    src = "class Foo:\n    pass\nx = 1  # fmt: skip\n"
    tree = lib2to3_parse(src)
    for leaf in tree.pre_order():
        if hasattr(leaf, "prefix") and "# fmt: skip" in leaf.prefix:
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            # Only x = 1 should be returned; classdef is excluded due to DEDENT stop
            from blib2to3.pytree import Node as BNode

            has_classdef = any(
                isinstance(n, BNode) and n.type == syms.classdef for n in result
            )
            assert not has_classdef, "classdef should not be in result"
            return
    pytest.fail("No fmt: skip leaf found")


def test_generate_ignored_nodes_asexpr_test(mode: Mode) -> None:
    # Lines 716, 722: asexpr_test inside with_stmt → promote to asexpr_test node
    from black import lib2to3_parse

    src = "with open('f') as fp:\n    pass\n"
    tree = lib2to3_parse(src)
    # Inject fmt: skip into the NEWLINE inside the suite
    for leaf in tree.pre_order():
        if (
            leaf.type == token.NEWLINE
            and leaf.parent is not None
            and leaf.parent.type == syms.suite
        ):
            leaf.prefix = "  # fmt: skip"
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            from blib2to3.pytree import Node as BNode

            # asexpr_test node should appear in result
            has_asexpr = any(
                isinstance(n, BNode) and n.type == syms.asexpr_test for n in result
            )
            assert has_asexpr, f"Expected asexpr_test in result, got: {result}"
            return
    pytest.fail("No NEWLINE leaf found in suite")


def test_generate_ignored_nodes_compound_stmt_header(mode: Mode) -> None:
    # Lines 733, 734, 735: compound statement header added for inline compound stmts
    from black import lib2to3_parse

    src = "if True: a = 1; b = 2  # fmt: skip\n"
    tree = lib2to3_parse(src)
    for leaf in tree.pre_order():
        if hasattr(leaf, "prefix") and "# fmt: skip" in leaf.prefix:
            comments = list_comments(leaf.prefix, is_endmarker=False, mode=mode)
            result = list(
                _generate_ignored_nodes_from_fmt_skip(leaf, comments[0], mode)
            )
            result_values = [
                n.value for n in result if isinstance(n, Leaf) and hasattr(n, "value")
            ]
            # Header nodes (if, True, :) must be prepended
            assert result_values[0] == "if"
            assert "True" in result_values
            assert ":" in result_values
            return
    pytest.fail("No fmt: skip leaf found")


def test_generate_ignored_nodes_suite_branch_empty(mode: Mode) -> None:
    # Lines 738, 744, 745: suite branch entered when leaf is NEWLINE inside a suite
    # with no prev_sibling on the suite itself
    newline = Leaf(token.NEWLINE, "\n", prefix="  # fmt: skip")
    Node(syms.suite, [newline])
    # suite has no parent → suite.prev_sibling = None → suite branch triggered
    comments = list_comments(newline.prefix, is_endmarker=False, mode=mode)
    result = list(_generate_ignored_nodes_from_fmt_skip(newline, comments[0], mode))
    # No siblings → empty result
    assert result == []


def test_generate_ignored_nodes_suite_branch_async(mode: Mode) -> None:
    # Lines 751, 752, 757, 758: async grandparent in suite branch
    # Construct: async_stmt -> [ASYNC, funcdef -> [suite -> [NEWLINE]]]
    async_leaf = Leaf(token.ASYNC, "async")
    newline = Leaf(token.NEWLINE, "\n", prefix="  # fmt: skip")
    suite_node = Node(syms.suite, [newline])
    funcdef = Node(syms.funcdef, [suite_node])
    Node(syms.async_stmt, [async_leaf, funcdef])
    # suite_node.prev_sibling = None → suite branch
    # grandparent (funcdef).prev_sibling = ASYNC → inserted into ignored_nodes
    comments = list_comments(newline.prefix, is_endmarker=False, mode=mode)
    result = list(_generate_ignored_nodes_from_fmt_skip(newline, comments[0], mode))
    assert len(result) == 1
    assert isinstance(result[0], Leaf)
    assert result[0].type == token.ASYNC


# ---------------------------------------------------------------------------
# generate_ignored_nodes
# ---------------------------------------------------------------------------


def test_generate_ignored_nodes_indent_triggers_early_return(mode: Mode) -> None:
    # Lines 519, 528: INDENT child whose next sibling contains fmt:on causes early return.
    # Container = suite; fmt:on is the first token in the only statement (right after INDENT).
    src = "if True:  # fmt: off\n    # fmt: on\n    x = 1\n"
    tree = lib2to3_parse(src)
    # The NEWLINE after "if True:" has "  # fmt: off" as prefix.
    target = next(
        leaf
        for leaf in tree.pre_order()
        if isinstance(leaf, Leaf) and "# fmt: off" in leaf.prefix
    )
    comments = list_comments(target.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comments if "# fmt: off" in c.value)
    result = list(generate_ignored_nodes(target, proto, mode))
    # Only NEWLINE is yielded before the early return at the INDENT check.
    assert len(result) == 1
    assert isinstance(result[0], Leaf)
    assert result[0].type == token.NEWLINE


def test_generate_ignored_nodes_node_child_contains_fmt_on_returns(mode: Mode) -> None:
    # Lines 529, 530, 531: iterates past children that don't contain fmt:on, then returns
    # when a Node child recursively contains fmt:on.
    src = "if True:  # fmt: off\n    x = 1\n    # fmt: on\n    y = 2\n"
    tree = lib2to3_parse(src)
    target = next(
        leaf
        for leaf in tree.pre_order()
        if isinstance(leaf, Leaf) and "# fmt: off" in leaf.prefix
    )
    comments = list_comments(target.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comments if "# fmt: off" in c.value)
    result = list(generate_ignored_nodes(target, proto, mode))
    # NEWLINE, INDENT, and simple_stmt(x=1) are yielded; simple_stmt(y=2) triggers return.
    result_types = [r.type for r in result]
    assert token.NEWLINE in result_types
    assert token.INDENT in result_types
    # simple_stmt (type 330) for "x = 1" is yielded
    from blib2to3.pytree import Node as BNode
    assert any(isinstance(r, BNode) for r in result)
    # simple_stmt for "y = 2" must NOT be in result (return was triggered before yielding it)
    result_values = [
        v
        for r in result
        if isinstance(r, BNode)
        for v in [str(r)]
    ]
    assert not any("y" in v for v in result_values)


def test_generate_ignored_nodes_closing_bracket_fmt_on_yielded(mode: Mode) -> None:
    # Lines 511 (True), 512, 517, 518: a CLOSING_BRACKET Leaf child has fmt:on in prefix;
    # it should be yielded and then the function returns.
    # Build a synthetic suite where RPAR is a direct child with "# fmt: on" in prefix.
    rpar_leaf = Leaf(token.RPAR, ")", prefix="\n    # fmt: on\n")
    name_x = Leaf(token.NAME, "x", prefix="    ")
    newline_inner = Leaf(token.NEWLINE, "\n")
    indent_leaf = Leaf(token.INDENT, "")
    simple = Node(syms.simple_stmt, [name_x, newline_inner])
    newline_outer = Leaf(token.NEWLINE, "\n", prefix="  # fmt: off")
    dedent_leaf = Leaf(token.DEDENT, "")
    Node(syms.suite, [newline_outer, indent_leaf, simple, rpar_leaf, dedent_leaf])

    comments = list_comments(newline_outer.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comments if "# fmt: off" in c.value)
    result = list(generate_ignored_nodes(newline_outer, proto, mode))

    # The RPAR with fmt:on must be yielded (closing-bracket courtesy), then function returns.
    assert any(isinstance(r, Leaf) and r.type == token.RPAR for r in result)


def test_stringify_node_standalone_comment_no_trailing_newline(mode: Mode) -> None:
    """stringify_node adds trailing newline to STANDALONE_COMMENT leaf without one."""
    from black.comments import _handle_regular_fmt_block

    sc_leaf = Leaf(STANDALONE_COMMENT, "# fmt: off\nx = 1\n# fmt: on")
    name_leaf = Leaf(token.NAME, "z")
    inner_node = Node(syms.simple_stmt, [sc_leaf, name_leaf])
    fmt_leaf = Leaf(token.NAME, "a", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [inner_node, fmt_leaf])

    comment = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[inner_node],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    # The STANDALONE_COMMENT value (no trailing \n) should have \n appended
    standalone = next(
        c for c in parent_node.children if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    assert "# fmt: off\nx = 1\n# fmt: on\n" in standalone.value


def test_stringify_node_standalone_comment_with_trailing_newline(mode: Mode) -> None:
    """stringify_node returns STANDALONE_COMMENT value unchanged when already ending with newline."""
    from black.comments import _handle_regular_fmt_block

    sc_leaf = Leaf(STANDALONE_COMMENT, "# comment\n")
    name_leaf = Leaf(token.NAME, "b")
    inner_node = Node(syms.simple_stmt, [sc_leaf, name_leaf])
    fmt_leaf = Leaf(token.NAME, "bb", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [inner_node, fmt_leaf])

    comment = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[inner_node],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # The STANDALONE_COMMENT already ended with \n; value preserved as-is in output
    assert "# comment\n" in standalone.value


def test_stringify_node_non_standalone_leaf(mode: Mode) -> None:
    """stringify_node returns str(n) for non-STANDALONE_COMMENT leaves."""
    from black.comments import _handle_regular_fmt_block

    # Mix: STANDALONE_COMMENT + regular NAME leaf
    sc_leaf = Leaf(STANDALONE_COMMENT, "# sc")
    regular_leaf = Leaf(token.NAME, "my_var")
    inner_node = Node(syms.simple_stmt, [sc_leaf, regular_leaf])
    fmt_leaf = Leaf(token.NAME, "x", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [inner_node, fmt_leaf])

    comment = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[inner_node],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # The NAME leaf should appear stringified in the output
    assert "my_var" in standalone.value


def test_stringify_node_nested_node_with_standalone_comment(mode: Mode) -> None:
    """stringify_node recursively processes children when n is a Node."""
    from black.comments import _handle_regular_fmt_block

    sc_inner = Leaf(STANDALONE_COMMENT, "# inner comment")
    regular_leaf = Leaf(token.NAME, "inner_var")
    nested_inner = Node(syms.simple_stmt, [sc_inner, regular_leaf])
    outer_node = Node(syms.suite, [nested_inner])
    fmt_leaf = Leaf(token.NAME, "cc", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [outer_node, fmt_leaf])

    comment = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[outer_node],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # Nested node recursion should stringify both STANDALONE_COMMENT and NAME children
    assert "# inner comment" in standalone.value
    assert "inner_var" in standalone.value


def test_generate_ignored_nodes_dedent_no_next_sibling_returns(mode: Mode) -> None:
    # Line 536: when the while loop reaches a DEDENT that has no next_sibling, it returns
    # without yielding that DEDENT.
    src = "if True:\n    # fmt: off\n    x = 1\n"
    tree = lib2to3_parse(src)
    target = next(
        leaf
        for leaf in tree.pre_order()
        if isinstance(leaf, Leaf) and "# fmt: off" in leaf.prefix
    )
    comments = list_comments(target.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comments if "# fmt: off" in c.value)
    result = list(generate_ignored_nodes(target, proto, mode))
    # simple_stmt(x=1) is yielded; DEDENT triggers early return (not yielded).
    assert len(result) == 1
    assert token.DEDENT not in [r.type for r in result if isinstance(r, Leaf)]


# ---------------------------------------------------------------------------
# _handle_regular_fmt_block: uncovered branches
# ---------------------------------------------------------------------------


def test_handle_regular_fmt_block_standalone_leaf_no_trailing_newline(
    mode: Mode,
) -> None:
    """Lines 419-422: ignored_nodes contains a STANDALONE_COMMENT Leaf without trailing newline."""
    from black.comments import _handle_regular_fmt_block

    # sc_leaf is a direct STANDALONE_COMMENT Leaf (not wrapped in a Node)
    sc_leaf = Leaf(STANDALONE_COMMENT, "# direct standalone comment")
    fmt_leaf = Leaf(token.NAME, "after", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [sc_leaf, fmt_leaf])

    comment_list = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment_list if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[sc_leaf],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # STANDALONE_COMMENT leaf value (no \n) gets \n appended before being joined
    assert "# direct standalone comment" in standalone.value


def test_handle_regular_fmt_block_node_stringify_with_standalone_and_regular_leaf(
    mode: Mode,
) -> None:
    """Lines 431-443: Node has STANDALONE_COMMENT + regular leaf; stringify_node handles both."""
    from black.comments import _handle_regular_fmt_block

    # Node contains a STANDALONE_COMMENT leaf (no trailing \n) and a regular NAME leaf
    sc_leaf = Leaf(STANDALONE_COMMENT, "# inner comment no newline")
    regular_leaf = Leaf(token.NAME, "my_identifier")
    inner_node = Node(syms.simple_stmt, [sc_leaf, regular_leaf])
    fmt_leaf = Leaf(token.NAME, "z", prefix="\n# fmt: off\n")
    parent_node = Node(syms.file_input, [inner_node, fmt_leaf])

    comment_list = list_comments(fmt_leaf.prefix, is_endmarker=False, mode=mode)
    proto = next(c for c in comment_list if "# fmt: off" in c.value)

    _handle_regular_fmt_block(
        ignored_nodes=[inner_node],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[],
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # stringify_node adds \n to STANDALONE_COMMENT leaf; regular leaf is str(n)
    assert "# inner comment no newline" in standalone.value
    assert "my_identifier" in standalone.value


def test_handle_regular_fmt_block_plain_leaf_with_nonempty_lines(
    mode: Mode,
) -> None:
    """Lines 447, 458-460: plain NAME Leaf in ignored_nodes; lines param triggers prefix extraction."""
    from black.comments import _handle_regular_fmt_block

    # plain NAME leaf (not STANDALONE_COMMENT, not Node) -> hits else branch (line 447)
    # prefix with \n -> triggers lines 459-460 when comment_lineno not in lines
    plain_leaf = Leaf(token.NAME, "plain_var", prefix="    \n    ")
    fmt_leaf = Leaf(token.NAME, "after")
    fmt_leaf.lineno = 10  # comment_lineno = 10 - 0 = 10, not in (1, 5)
    parent_node = Node(syms.file_input, [plain_leaf, fmt_leaf])

    proto = ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )

    _handle_regular_fmt_block(
        ignored_nodes=[plain_leaf],
        comment=proto,
        previous_consumed=0,
        is_fmt_skip=False,
        lines=[(1, 5)],  # comment_lineno=10 not in [1,5] -> triggers prefix extraction
        leaf=fmt_leaf,
    )
    standalone = next(
        c for c in parent_node.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # plain_var is stringified via else branch; fmt_off_prefix extracted from prefix with \n
    assert "plain_var" in standalone.value


# ---------------------------------------------------------------------------
# _handle_comment_only_fmt_block
# ---------------------------------------------------------------------------

def _make_dummy_comment() -> ProtoComment:
    """Return a dummy ProtoComment used as placeholder argument."""
    return ProtoComment(
        type=token.COMMENT,
        value="# fmt: off",
        newlines=0,
        consumed=10,
        form_feed=False,
        leading_whitespace="",
    )


def test_handle_comment_only_fmt_block_returns_false_no_directives(
    mode: Mode,
) -> None:
    # No fmt:off/on in prefix → both indices remain None → returns False (line 271-272)
    prefix = "\n# regular comment\n# another comment\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is False


def test_handle_comment_only_fmt_block_returns_false_fmt_off_only(
    mode: Mode,
) -> None:
    # fmt:off present but no matching fmt:on → fmt_on_idx stays None → returns False
    prefix = "\n# fmt: off\n# some content\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is False


def test_handle_comment_only_fmt_block_returns_false_fmt_on_only(
    mode: Mode,
) -> None:
    # fmt:on present but no fmt:off → fmt_off_idx stays None → returns False
    prefix = "\n# some content\n# fmt: on\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is False


def test_handle_comment_only_fmt_block_basic_returns_true(
    mode: Mode,
) -> None:
    # fmt:off followed by fmt:on → inserts STANDALONE_COMMENT, returns True (lines 254-330)
    prefix = "\n# fmt: off\n# content\n# fmt: on\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    # A STANDALONE_COMMENT should have been inserted into parent
    sc_children = [
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    ]
    assert len(sc_children) == 1


def test_handle_comment_only_fmt_block_standalone_comment_value(
    mode: Mode,
) -> None:
    # Verify hidden_value contains fmt:off + content + fmt:on (lines 282-285)
    prefix = "\n# fmt: off\n# preserved content\n# fmt: on\n"
    leaf = Leaf(token.NAME, "y", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    sc = next(
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    assert "# fmt: off" in sc.value
    assert "# preserved content" in sc.value
    assert "# fmt: on" in sc.value


def test_handle_comment_only_fmt_block_hidden_value_strips_trailing_newline(
    mode: Mode,
) -> None:
    # hidden_value ends with \n → should be stripped (lines 284-285)
    # Use an empty line before fmt:on so content_between ends with \n
    prefix = "\n# fmt: off\n# content\n\n# fmt: on\n"
    leaf = Leaf(token.NAME, "z", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    sc = next(
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # hidden_value should NOT end with \n after stripping
    assert not sc.value.endswith("\n")


def test_handle_comment_only_fmt_block_fmt_off_idx_zero_uses_previous_consumed(
    mode: Mode,
) -> None:
    # fmt:off is at idx 0 → pre_fmt_off_consumed = previous_consumed (lines 289-291)
    prefix = "\n# fmt: off\n# c\n# fmt: on\n"
    leaf = Leaf(token.NAME, "a", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    # Pass previous_consumed=5 to verify it's used for prefix building
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 5, mode)
    assert result is True
    sc = next(
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    # standalone_comment_prefix starts with original_prefix[:5]
    assert prefix[:5] in sc.prefix


def test_handle_comment_only_fmt_block_fmt_off_not_first_comment(
    mode: Mode,
) -> None:
    # fmt:off is NOT at idx 0 → pre_fmt_off_consumed uses last-comment-before-fmtoff consumed
    # (lines 293-295)
    prefix = "\n# leading comment\n# fmt: off\n# c\n# fmt: on\n"
    leaf = Leaf(token.NAME, "b", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    sc_children = [
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    ]
    assert len(sc_children) == 1


def test_handle_comment_only_fmt_block_updates_leaf_prefix(
    mode: Mode,
) -> None:
    # leaf.prefix is updated to content after fmt:on consumed position (line 307)
    prefix = "\n# fmt: off\n# c\n# fmt: on\nremaining_whitespace"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    # After processing, leaf.prefix should be what came after fmt:on consumed pos
    assert "# fmt: off" not in leaf.prefix
    assert "# fmt: on" not in leaf.prefix


def test_handle_comment_only_fmt_block_fmt_off_prefix_no_newline(
    mode: Mode,
) -> None:
    # fmt_off_prefix has no newline → not split (line 301-304, else branch)
    # This occurs when fmt:off is a trailing comment (on the same line as other code)
    # We simulate: first comment is trailing "# fmt: off" (at index 0 in list_comments)
    prefix = "  # fmt: off\n# content\n# fmt: on\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    sc_children = [
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    ]
    assert len(sc_children) == 1


def test_handle_comment_only_fmt_block_leaf_idx_found(
    mode: Mode,
) -> None:
    # Verifies leaf_idx is found (lines 313-317, 319) and STANDALONE_COMMENT inserted
    # at the correct position (before leaf)
    prefix = "\n# fmt: off\n# body\n# fmt: on\n"
    leaf = Leaf(token.NAME, "target", prefix=prefix)
    other = Leaf(token.NAME, "other")
    parent = Node(syms.simple_stmt, [other, leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    # STANDALONE_COMMENT should be inserted before `leaf` (target) in parent
    leaf_pos = next(
        idx for idx, c in enumerate(parent.children) if c is leaf
    )
    sc_pos = next(
        idx for idx, c in enumerate(parent.children)
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    )
    assert sc_pos < leaf_pos


def test_handle_comment_only_fmt_block_yapf_directives(
    mode: Mode,
) -> None:
    # yapf: disable / yapf: enable are also valid fmt directives (FMT_OFF / FMT_ON)
    prefix = "\n# yapf: disable\n# some code\n# yapf: enable\n"
    leaf = Leaf(token.NAME, "x", prefix=prefix)
    parent = Node(syms.simple_stmt, [leaf, Leaf(token.NEWLINE, "\n")])
    result = _handle_comment_only_fmt_block(leaf, _make_dummy_comment(), 0, mode)
    assert result is True
    sc_children = [
        c for c in parent.children
        if isinstance(c, Leaf) and c.type == STANDALONE_COMMENT
    ]
    assert len(sc_children) == 1
