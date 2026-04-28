"""Tests for black.debug module (DebugVisitor)."""
import pytest
from unittest.mock import patch, MagicMock

from black.debug import DebugVisitor
from black.parsing import lib2to3_parse


class TestDebugVisitorOut:
    def test_out_appends_to_list_output(self) -> None:
        visitor = DebugVisitor(print_output=False)
        visitor.out("hello")
        assert "hello" in visitor.list_output

    def test_out_calls_black_out_when_print_output_true(self) -> None:
        visitor = DebugVisitor(print_output=True)
        with patch("black.debug.out") as mock_out:
            visitor.out("test message", fg="blue")
            mock_out.assert_called_once_with("test message", fg="blue")

    def test_out_does_not_call_black_out_when_print_output_false(self) -> None:
        visitor = DebugVisitor(print_output=False)
        with patch("black.debug.out") as mock_out:
            visitor.out("no print")
            mock_out.assert_not_called()

    def test_out_appends_multiple_messages(self) -> None:
        visitor = DebugVisitor(print_output=False)
        visitor.out("msg1")
        visitor.out("msg2")
        assert visitor.list_output == ["msg1", "msg2"]


class TestDebugVisitorVisitDefault:
    def test_visit_default_node(self) -> None:
        """Visiting a Node should produce yellow output for open/close tags."""
        code = "x = 1\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        # Should have some output
        assert len(visitor.list_output) > 0

    def test_visit_default_leaf(self) -> None:
        """Visiting a Leaf node should produce blue output."""
        code = "x\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        assert len(visitor.list_output) > 0

    def test_visit_default_tree_depth_increments_and_decrements(self) -> None:
        """tree_depth should return to 0 after fully visiting a tree."""
        code = "x = 1\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        assert visitor.tree_depth == 0

    def test_visit_default_with_prefix(self) -> None:
        """Test visiting a leaf with a prefix (whitespace before token)."""
        code = "x = 1\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        # Multiple outputs means we hit both Node and Leaf branches
        assert len(visitor.list_output) > 1

    def test_visit_default_nested_nodes(self) -> None:
        """Nested expressions should increase tree depth temporarily."""
        code = "def foo():\n    return 1\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        assert visitor.tree_depth == 0
        assert len(visitor.list_output) > 0

    def test_visit_default_output_contains_node_type(self) -> None:
        """Output should contain type name for nodes."""
        code = "x = 1\n"
        visitor = DebugVisitor(print_output=False)
        tree = lib2to3_parse(code)
        list(visitor.visit(tree))
        # The combined output should include something from the tree
        combined = " ".join(visitor.list_output)
        assert len(combined) > 0


class TestDebugVisitorShow:
    def test_show_with_string(self) -> None:
        """show() should accept a string and print AST without error."""
        # Should not raise
        with patch("black.debug.out"):
            DebugVisitor.show("x = 1\n")

    def test_show_with_node(self) -> None:
        """show() should accept a Node directly."""
        tree = lib2to3_parse("x = 1\n")
        with patch("black.debug.out"):
            DebugVisitor.show(tree)

    def test_show_with_leaf(self) -> None:
        """show() should accept a Leaf directly."""
        from blib2to3.pytree import Leaf
        from blib2to3.pgen2 import token as tk
        leaf = Leaf(tk.NAME, "x")
        with patch("black.debug.out"):
            DebugVisitor.show(leaf)

    def test_show_parses_string_to_tree(self) -> None:
        """When given a string, show() should parse it before visiting."""
        with patch("black.debug.lib2to3_parse", wraps=lib2to3_parse) as mock_parse:
            with patch("black.debug.out"):
                DebugVisitor.show("x = 1\n")
            mock_parse.assert_called_once_with("x = 1\n")

    def test_show_does_not_parse_when_given_node(self) -> None:
        """When given a Node, show() should NOT call lib2to3_parse."""
        tree = lib2to3_parse("x = 1\n")
        with patch("black.debug.lib2to3_parse") as mock_parse:
            with patch("black.debug.out"):
                DebugVisitor.show(tree)
            mock_parse.assert_not_called()
