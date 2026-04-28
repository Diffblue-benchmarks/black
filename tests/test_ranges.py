"""Unit tests for black/ranges.py."""
import pytest

from black.parsing import lib2to3_parse
from black.ranges import (
    _LinesMapping,
    _calculate_lines_mappings,
    _contains_standalone_comment,
    _convert_node_to_standalone_comment,
    _convert_nodes_to_standalone_comment,
    _convert_unchanged_line_by_line,
    _find_lines_mapping_index,
    _get_line_range,
    _leaf_line_end,
    adjusted_lines,
    convert_unchanged_lines,
    is_valid_line_range,
    parse_line_ranges,
    sanitized_lines,
)
from black.nodes import (
    STANDALONE_COMMENT,
    Leaf,
    Node,
    first_leaf,
    last_leaf,
    syms,
)
from blib2to3.pgen2.token import NEWLINE


# ---------------------------------------------------------------------------
# parse_line_ranges
# ---------------------------------------------------------------------------


def test_parse_line_ranges_basic():
    result = parse_line_ranges(["1-5", "10-20"])
    assert result == [(1, 5), (10, 20)]


def test_parse_line_ranges_single():
    result = parse_line_ranges(["3-3"])
    assert result == [(3, 3)]


def test_parse_line_ranges_empty():
    result = parse_line_ranges([])
    assert result == []


def test_parse_line_ranges_invalid_format_no_dash():
    with pytest.raises(ValueError, match="Incorrect --line-ranges format"):
        parse_line_ranges(["1to5"])


def test_parse_line_ranges_invalid_format_too_many_parts():
    with pytest.raises(ValueError, match="Incorrect --line-ranges format"):
        parse_line_ranges(["1-2-3"])


def test_parse_line_ranges_invalid_non_integer():
    with pytest.raises(ValueError, match="Incorrect --line-ranges value"):
        parse_line_ranges(["a-b"])


def test_parse_line_ranges_invalid_start_non_integer():
    with pytest.raises(ValueError, match="Incorrect --line-ranges value"):
        parse_line_ranges(["a-5"])


# ---------------------------------------------------------------------------
# is_valid_line_range
# ---------------------------------------------------------------------------


def test_is_valid_line_range_valid():
    assert is_valid_line_range((1, 5)) is True


def test_is_valid_line_range_same():
    assert is_valid_line_range((3, 3)) is True


def test_is_valid_line_range_invalid():
    assert is_valid_line_range((5, 3)) is False


def test_is_valid_line_range_empty_tuple():
    # Empty tuple is falsy, so returns True
    assert is_valid_line_range(()) is True


# ---------------------------------------------------------------------------
# sanitized_lines
# ---------------------------------------------------------------------------


def test_sanitized_lines_empty_src():
    result = sanitized_lines([(1, 5)], "")
    assert list(result) == []


def test_sanitized_lines_basic():
    src = "line1\nline2\nline3\n"
    result = sanitized_lines([(1, 2)], src)
    assert list(result) == [(1, 2)]


def test_sanitized_lines_clamps_start():
    src = "line1\nline2\nline3\n"
    result = sanitized_lines([(-5, 2)], src)
    assert list(result) == [(1, 2)]


def test_sanitized_lines_clamps_end():
    src = "line1\nline2\nline3\n"
    result = sanitized_lines([(1, 100)], src)
    assert list(result) == [(1, 3)]


def test_sanitized_lines_start_beyond_src():
    src = "line1\nline2\nline3\n"
    result = sanitized_lines([(100, 200)], src)
    assert list(result) == []


def test_sanitized_lines_end_before_start_after_clamping():
    # start=0 clamped to 1, end=0 => end < start, skip
    src = "line1\nline2\n"
    result = sanitized_lines([(0, 0)], src)
    assert list(result) == []


def test_sanitized_lines_no_trailing_newline():
    src = "line1\nline2"
    result = sanitized_lines([(1, 2)], src)
    assert list(result) == [(1, 2)]


def test_sanitized_lines_multiple_ranges():
    src = "a\nb\nc\nd\ne\n"
    result = sanitized_lines([(1, 2), (4, 5)], src)
    assert list(result) == [(1, 2), (4, 5)]


# ---------------------------------------------------------------------------
# _calculate_lines_mappings
# ---------------------------------------------------------------------------


def test_calculate_lines_mappings_identical():
    src = "a\nb\nc\n"
    mappings = _calculate_lines_mappings(src, src)
    # All lines are identical; there should be unchanged blocks covering the content
    unchanged = [m for m in mappings if not m.is_changed_block]
    assert len(unchanged) >= 1


def test_calculate_lines_mappings_one_line_change():
    original = "import re\ndef func(arg1,\n  arg2, arg3):\n  pass\n"
    modified = "import re\ndef func(arg1, arg2, arg3):\n  pass\n"
    mappings = _calculate_lines_mappings(original, modified)
    # Should have at least one changed block
    changed = [m for m in mappings if m.is_changed_block]
    assert len(changed) >= 1


def test_calculate_lines_mappings_empty_to_nonempty():
    mappings = _calculate_lines_mappings("", "a\nb\n")
    # Empty source to non-empty: result should be empty or have only sentinel blocks
    # Just verify it returns without error and is a sequence
    assert mappings is not None


def test_calculate_lines_mappings_nonempty_to_empty():
    mappings = _calculate_lines_mappings("a\nb\n", "")
    # Non-empty source to empty: result should be empty or have only sentinel blocks
    assert mappings is not None


def test_calculate_lines_mappings_both_empty():
    mappings = _calculate_lines_mappings("", "")
    assert list(mappings) == []


# ---------------------------------------------------------------------------
# _find_lines_mapping_index
# ---------------------------------------------------------------------------


def _make_mapping(os: int, oe: int, ms: int, me: int, changed: bool) -> _LinesMapping:
    return _LinesMapping(
        original_start=os,
        original_end=oe,
        modified_start=ms,
        modified_end=me,
        is_changed_block=changed,
    )


def test_find_lines_mapping_index_found():
    mappings = [
        _make_mapping(1, 1, 1, 1, False),
        _make_mapping(2, 3, 2, 2, True),
        _make_mapping(4, 4, 3, 3, False),
    ]
    assert _find_lines_mapping_index(2, mappings, 0) == 1
    assert _find_lines_mapping_index(3, mappings, 0) == 1
    assert _find_lines_mapping_index(4, mappings, 0) == 2


def test_find_lines_mapping_index_not_found():
    mappings = [
        _make_mapping(1, 2, 1, 2, False),
    ]
    # Line 5 is beyond all mappings
    idx = _find_lines_mapping_index(5, mappings, 0)
    assert idx == len(mappings)


def test_find_lines_mapping_index_start_index():
    mappings = [
        _make_mapping(1, 1, 1, 1, False),
        _make_mapping(2, 3, 2, 3, False),
        _make_mapping(4, 5, 4, 5, False),
    ]
    # Starting from index 1 should skip the first mapping
    assert _find_lines_mapping_index(4, mappings, 1) == 2


# ---------------------------------------------------------------------------
# adjusted_lines
# ---------------------------------------------------------------------------


def test_adjusted_lines_no_changes():
    src = "a\nb\nc\n"
    result = adjusted_lines([(1, 2)], src, src)
    assert result == [(1, 2)]


def test_adjusted_lines_with_change():
    original = "import re\ndef func(arg1,\n  arg2, arg3):\n  pass\n"
    modified = "import re\ndef func(arg1, arg2, arg3):\n  pass\n"
    # Lines 2-3 are changed; after adjustment they should map to the new block
    result = adjusted_lines([(2, 3)], original, modified)
    assert len(result) >= 1


def test_adjusted_lines_empty_lines():
    src = "a\nb\n"
    result = adjusted_lines([], src, src)
    assert result == []


def test_adjusted_lines_out_of_range():
    src = "a\nb\n"
    # Line 100 is beyond the source, should be handled gracefully
    result = adjusted_lines([(100, 200)], src, src)
    assert result == []


# ---------------------------------------------------------------------------
# _leaf_line_end
# ---------------------------------------------------------------------------


def test_leaf_line_end_newline():
    src_node = lib2to3_parse("x = 1\n")
    # Find NEWLINE leaf
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    assert _leaf_line_end(newline) == newline.lineno


def test_leaf_line_end_normal_leaf():
    src_node = lib2to3_parse("x = 1\n")
    fl = first_leaf(src_node)
    assert fl is not None
    # 'x' is on line 1
    assert _leaf_line_end(fl) == 1


def test_leaf_line_end_multiline_string():
    src_node = lib2to3_parse('x = """line1\nline2\nline3"""\n')
    # Find the string leaf
    string_leaf = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "value") and "line1" in getattr(leaf, "value", ""):
            string_leaf = leaf
            break
    assert string_leaf is not None
    end = _leaf_line_end(string_leaf)
    assert end > string_leaf.lineno


# ---------------------------------------------------------------------------
# _get_line_range
# ---------------------------------------------------------------------------


def test_get_line_range_leaf():
    src_node = lib2to3_parse("x = 1\n")
    fl = first_leaf(src_node)
    assert fl is not None
    result = _get_line_range(fl)
    assert 1 in result


def test_get_line_range_node():
    src_node = lib2to3_parse("x = 1\n")
    result = _get_line_range(src_node)
    assert 1 in result


def test_get_line_range_empty_list():
    result = _get_line_range([])
    assert result == set()


def test_get_line_range_list_of_nodes():
    src_node = lib2to3_parse("x = 1\ny = 2\n")
    children = list(src_node.children)
    result = _get_line_range(children)
    assert len(result) >= 1


# ---------------------------------------------------------------------------
# _contains_standalone_comment
# ---------------------------------------------------------------------------


def test_contains_standalone_comment_leaf_false():
    src_node = lib2to3_parse("x = 1\n")
    fl = first_leaf(src_node)
    assert fl is not None
    assert _contains_standalone_comment(fl) is False


def test_contains_standalone_comment_node_false():
    src_node = lib2to3_parse("x = 1\n")
    assert _contains_standalone_comment(src_node) is False


def test_contains_standalone_comment_with_standalone():
    src_node = lib2to3_parse("x = 1\n")
    fl = first_leaf(src_node)
    assert fl is not None
    # Create a STANDALONE_COMMENT leaf and insert it
    sc_leaf = Leaf(STANDALONE_COMMENT, "# comment\n")
    # Test that a node containing STANDALONE_COMMENT returns True
    assert _contains_standalone_comment(sc_leaf) is True


# ---------------------------------------------------------------------------
# convert_unchanged_lines
# ---------------------------------------------------------------------------


def test_convert_unchanged_lines_basic():
    src = "x = 1\ny = 2\nz = 3\n"
    src_node = lib2to3_parse(src)
    # Convert only line 1; lines 2-3 should become STANDALONE_COMMENT
    convert_unchanged_lines(src_node, [(1, 1)])
    # Just verify it doesn't raise; the tree is modified in place


def test_convert_unchanged_lines_all_lines():
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    # All lines are included, so nothing should be converted
    convert_unchanged_lines(src_node, [(1, 2)])
    # Just verify it doesn't raise


def test_convert_unchanged_lines_empty_ranges():
    src = "x = 1\n"
    src_node = lib2to3_parse(src)
    # No lines are in the range
    convert_unchanged_lines(src_node, [])
    # Just verify it doesn't raise


# ---------------------------------------------------------------------------
# _convert_unchanged_line_by_line
# ---------------------------------------------------------------------------


def test_convert_unchanged_line_by_line_no_change():
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    lines_set = {1, 2}
    # All lines are in the set, nothing should be converted
    _convert_unchanged_line_by_line(src_node, lines_set)
    assert _contains_standalone_comment(src_node) is False


def test_convert_unchanged_line_by_line_converts():
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    lines_set = {1}  # Only line 1 is "changed"; line 2 should be converted
    _convert_unchanged_line_by_line(src_node, lines_set)
    # The tree has been modified in place; we just check it doesn't raise


def test_convert_unchanged_line_by_line_function():
    src = "def foo():\n    x = 1\n    y = 2\n"
    src_node = lib2to3_parse(src)
    lines_set = {1, 2}  # Only lines 1-2 are "changed"
    _convert_unchanged_line_by_line(src_node, lines_set)
    # Tree modified in place, no exception expected


# ---------------------------------------------------------------------------
# _convert_node_to_standalone_comment
# ---------------------------------------------------------------------------


def test_convert_node_to_standalone_comment_no_parent():
    src_node = lib2to3_parse("x = 1\n")
    # The root node has no parent, so should return without error
    _convert_node_to_standalone_comment(src_node)
    # No change expected since no parent


def test_convert_node_to_standalone_comment_basic():
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    # Get the first statement
    child = src_node.children[0]
    _convert_node_to_standalone_comment(child)
    # The tree has been modified


def test_convert_node_to_standalone_comment_no_leaves():
    # Covers line 314: early return when first or last leaf is None (empty node)
    src_node = lib2to3_parse("x = 1\n")
    empty_node = Node(syms.simple_stmt, [])
    src_node.append_child(empty_node)
    # first_leaf of an empty node returns None -> return at line 314
    _convert_node_to_standalone_comment(empty_node)
    # Should complete without error and not modify the tree meaningfully


def test_convert_node_to_standalone_comment_single_leaf():
    # Covers line 323: early return when first is last (single-leaf node)
    src_node = lib2to3_parse("x = 1\n")
    single_leaf = Leaf(1, "y")
    src_node.append_child(single_leaf)
    # first_leaf is single_leaf and last_leaf is single_leaf -> return at line 323
    _convert_node_to_standalone_comment(single_leaf)
    # Should return without modifying anything


def test_convert_node_to_standalone_comment_decorated():
    # Covers lines 341 and 344: node.type == syms.decorated branch
    src = "@some_decorator\ndef func(): pass\n"
    src_node = lib2to3_parse(src)
    # Find the decorated node in the tree
    decorated_node = None
    for child in src_node.children:
        if hasattr(child, "type") and child.type == syms.decorated:
            decorated_node = child
            break
    assert decorated_node is not None, "Expected a decorated node in parse tree"
    _convert_node_to_standalone_comment(decorated_node)
    # The decorated node should have been replaced by a STANDALONE_COMMENT
    result_types = [c.type for c in src_node.children]
    assert STANDALONE_COMMENT in result_types


# ---------------------------------------------------------------------------
# _convert_nodes_to_standalone_comment
# ---------------------------------------------------------------------------


def test_convert_nodes_to_standalone_comment_empty():
    src_node = lib2to3_parse("x = 1\n")
    # Find a NEWLINE leaf to pass as newline parameter
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    # Empty nodes list should return without error
    _convert_nodes_to_standalone_comment([], newline=newline)


def test_convert_nodes_to_standalone_comment_with_nodes():
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    # Get first child's children as "nodes"
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    # Just check it doesn't raise
    child = src_node.children[0]
    if child.parent:
        _convert_nodes_to_standalone_comment([child], newline=newline)


def test_convert_nodes_to_standalone_comment_no_parent():
    # Node without a parent -> early return on line 366 (not parent)
    orphan = Leaf(1, "x")  # no parent assigned
    assert orphan.parent is None
    src_node = lib2to3_parse("y = 1\n")
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    # Should return early without error because orphan.parent is None
    _convert_nodes_to_standalone_comment([orphan], newline=newline)


def test_convert_nodes_to_standalone_comment_with_newline_prefix():
    # newline has a trailing comment prefix -> covers lines 372-373
    src = "x = 1\ny = 2\n"
    src_node = lib2to3_parse(src)
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    newline.prefix = "  # trailing comment"
    child = src_node.children[0]
    _convert_nodes_to_standalone_comment([child], newline=newline)
    # The prefix should have been cleared
    assert newline.prefix == ""


def test_convert_nodes_to_standalone_comment_multiple_nodes():
    # Multiple nodes -> covers line 376 (node.remove() in for loop)
    src = "x = 1\ny = 2\nz = 3\n"
    src_node = lib2to3_parse(src)
    newline = None
    for leaf in src_node.pre_order():
        if hasattr(leaf, "type") and leaf.type == NEWLINE:
            newline = leaf
            break
    assert newline is not None
    children = list(src_node.children[:2])
    _convert_nodes_to_standalone_comment(children, newline=newline)


# ---------------------------------------------------------------------------
# _TopLevelStatementsVisitor integration via convert_unchanged_lines
# ---------------------------------------------------------------------------


def test_top_level_visitor_multistatement():
    src = "import os\nimport sys\nx = 1\n"
    src_node = lib2to3_parse(src)
    # Only line 3 is in range; lines 1-2 should be collapsed
    convert_unchanged_lines(src_node, [(3, 3)])
    # No exception expected


def test_top_level_visitor_with_function():
    src = "def foo():\n    pass\n\ndef bar():\n    return 1\n"
    src_node = lib2to3_parse(src)
    # Only foo() is in range
    convert_unchanged_lines(src_node, [(1, 2)])
    # No exception expected


def test_top_level_visitor_with_class():
    src = "class Foo:\n    def method(self):\n        pass\n"
    src_node = lib2to3_parse(src)
    convert_unchanged_lines(src_node, [(1, 3)])
    # No exception expected


# ---------------------------------------------------------------------------
# _convert_unchanged_line_by_line – match_stmt branch (lines 264-270)
# ---------------------------------------------------------------------------


def test_convert_unchanged_line_by_line_match_stmt_no_intersection():
    # Exercises lines 264-270: match_stmt branch where subject is not in lines_set
    src = "match x:\n    case 1:\n        pass\n    case 2:\n        pass\n"
    src_node = lib2to3_parse(src)
    # lines_set does not include line 1 (the match header line)
    # so nodes_to_ignore (match subject) does not intersect -> conversion happens
    lines_set = {2, 3, 4, 5}
    _convert_unchanged_line_by_line(src_node, lines_set)
    # Tree modified in-place; no exception expected


def test_convert_unchanged_line_by_line_match_stmt_with_intersection():
    # Exercises lines 264-269: match_stmt branch where subject IS in lines_set
    src = "match x:\n    case 1:\n        pass\n"
    src_node = lib2to3_parse(src)
    # lines_set contains line 1 (the match header) -> no conversion
    lines_set = {1, 2, 3}
    _convert_unchanged_line_by_line(src_node, lines_set)
    # Tree should NOT have STANDALONE_COMMENTs for the match header
    assert _contains_standalone_comment(src_node) is False


# ---------------------------------------------------------------------------
# _convert_unchanged_line_by_line – async suite branch (lines 289, 291)
# ---------------------------------------------------------------------------


def test_convert_unchanged_line_by_line_async_suite_adds_async_token():
    # Exercises line 289: async function where grandparent.prev_sibling is ASYNC
    # Also exercises line 291: conversion happens when range not in lines_set
    src = "async def foo():\n    x = 1\n    y = 2\n"
    src_node = lib2to3_parse(src)
    # lines_set contains only lines 2-3 (body), not line 1 (def header with ASYNC)
    # so nodes_to_ignore (def tokens + ASYNC) don't intersect with lines_set
    lines_set = {2, 3}
    _convert_unchanged_line_by_line(src_node, lines_set)
    # Tree modified in-place; no exception expected


def test_convert_unchanged_line_by_line_async_suite_intersects():
    # Exercises lines 283-291 suite branch: async function where lines_set includes
    # line 1, so no conversion happens (line 291 skipped)
    src = "async def foo():\n    x = 1\n"
    src_node = lib2to3_parse(src)
    # lines_set includes line 1 (the async def header) -> range intersects -> no conversion
    lines_set = {1, 2}
    _convert_unchanged_line_by_line(src_node, lines_set)
    assert _contains_standalone_comment(src_node) is False


# ---------------------------------------------------------------------------
# _convert_unchanged_line_by_line – decorators ancestor branch (line 301)
# ---------------------------------------------------------------------------


def test_convert_unchanged_line_by_line_multiple_decorators_not_in_range():
    # Exercises line 301: ancestor.type == syms.decorator and parent is syms.decorators
    # When decorator lines are not in lines_set, ancestor is promoted to decorators node
    src = "@dec1\n@dec2\ndef foo():\n    pass\n"
    src_node = lib2to3_parse(src)
    # lines_set contains only lines 3-4 (function body), not decorator lines 1-2
    # The NEWLINE after @dec1 has ancestor=decorator whose parent=decorators -> line 301
    lines_set = {3, 4}
    _convert_unchanged_line_by_line(src_node, lines_set)
    # Tree modified in-place; no exception expected


def test_convert_unchanged_line_by_line_multiple_decorators_in_range():
    # Exercises lines 296-300: decorator check but intersection prevents conversion
    src = "@dec1\n@dec2\ndef foo():\n    pass\n"
    src_node = lib2to3_parse(src)
    # All lines in the set -> no conversion
    lines_set = {1, 2, 3, 4}
    _convert_unchanged_line_by_line(src_node, lines_set)
    assert _contains_standalone_comment(src_node) is False
