"""Tests for black.handle_ipynb_magics module."""
import ast
import string
from unittest.mock import MagicMock, patch

import pytest

from black.handle_ipynb_magics import (
    CellMagic,
    CellMagicFinder,
    MagicFinder,
    Replacement,
    _get_code_start,
    _get_str_args,
    _is_ipython_magic,
    create_token,
    get_token,
    jupyter_dependencies_are_installed,
    mask_cell,
    put_trailing_semicolon_back,
    remove_trailing_semicolon,
    replace_cell_magics,
    replace_magics,
    unmask_cell,
    validate_cell,
)
from black.mode import Mode
from black.report import NothingChanged


# ---- create_token ----


def test_create_token_single_char():
    token = create_token(1)
    assert len(token) == 1
    assert token in string.ascii_letters


def test_create_token_two_chars():
    token = create_token(2)
    assert len(token) == 2
    assert token[0] == "_"


def test_create_token_three_chars():
    token = create_token(3)
    assert len(token) == 3
    assert token[0] == "_"


def test_create_token_four_or_more_chars():
    token = create_token(4)
    assert token.startswith('b"')
    assert token.endswith('"')


def test_create_token_large():
    token = create_token(20)
    assert token.startswith('b"')
    assert token.endswith('"')


def test_create_token_asserts_on_zero():
    with pytest.raises(AssertionError):
        create_token(0)


# ---- _get_code_start ----


def test_get_code_start_empty():
    assert _get_code_start("") == ""


def test_get_code_start_only_comments():
    assert _get_code_start("# comment\n# another") == ""


def test_get_code_start_with_code():
    result = _get_code_start("x = 1\ny = 2")
    assert result == "x = 1"


def test_get_code_start_skips_comments():
    result = _get_code_start("# comment\nx = 1")
    assert result == "x = 1"


def test_get_code_start_strips_leading_spaces():
    result = _get_code_start("   x = 1")
    assert result == "x = 1"


def test_get_code_start_cell_magic():
    result = _get_code_start("%%time\nfoo()")
    assert result == "%%time"


# ---- _is_ipython_magic ----


def _make_ipython_magic_attr() -> ast.Attribute:
    """Return an ast.Attribute representing get_ipython().run_line_magic(...)."""
    tree = ast.parse("get_ipython().run_line_magic('x', 'y')")
    call = tree.body[0].value  # type: ignore[attr-defined]
    return call.func  # ast.Attribute


def test_is_ipython_magic_true():
    attr = _make_ipython_magic_attr()
    assert _is_ipython_magic(attr) is True


def test_is_ipython_magic_false_for_name_node():
    node = ast.parse("x").body[0].value  # ast.Name  # type: ignore[attr-defined]
    assert _is_ipython_magic(node) is False


def test_is_ipython_magic_false_for_non_get_ipython():
    tree = ast.parse("foo().bar")
    node = tree.body[0].value  # type: ignore[attr-defined]
    assert _is_ipython_magic(node) is False


# ---- _get_str_args ----


def test_get_str_args_empty():
    assert _get_str_args([]) == []


def test_get_str_args_single():
    tree = ast.parse("f('hello')")
    args = tree.body[0].value.args  # type: ignore[attr-defined]
    assert _get_str_args(args) == ["hello"]


def test_get_str_args_multiple():
    tree = ast.parse("f('a', 'b', 'c')")
    args = tree.body[0].value.args  # type: ignore[attr-defined]
    assert _get_str_args(args) == ["a", "b", "c"]


# ---- CellMagic.header ----


def test_cell_magic_header_with_params():
    cm = CellMagic(name="time", params="-n1", body="foo()\n")
    assert cm.header == "%%time -n1"


def test_cell_magic_header_without_params_empty_string():
    cm = CellMagic(name="time", params="", body="foo()\n")
    assert cm.header == "%%time"


def test_cell_magic_header_none_params():
    cm = CellMagic(name="timeit", params=None, body="foo()\n")
    assert cm.header == "%%timeit"


# ---- CellMagicFinder ----


def test_cell_magic_finder_init_default():
    finder = CellMagicFinder()
    assert finder.cell_magic is None


def test_cell_magic_finder_init_with_value():
    cm = CellMagic(name="time", params="", body="foo()\n")
    finder = CellMagicFinder(cell_magic=cm)
    assert finder.cell_magic is cm


def test_cell_magic_finder_visit_expr_finds_cell_magic():
    src = "get_ipython().run_cell_magic('time', '', 'foo()\\n')"
    tree = ast.parse(src)
    finder = CellMagicFinder()
    finder.visit(tree)
    assert finder.cell_magic is not None
    assert finder.cell_magic.name == "time"
    assert finder.cell_magic.params == ""
    assert finder.cell_magic.body == "foo()\n"


def test_cell_magic_finder_visit_expr_no_match():
    tree = ast.parse("x = 1")
    finder = CellMagicFinder()
    finder.visit(tree)
    assert finder.cell_magic is None


def test_cell_magic_finder_visit_expr_with_params():
    src = "get_ipython().run_cell_magic('time', '-n1', 'foo()\\n')"
    tree = ast.parse(src)
    finder = CellMagicFinder()
    finder.visit(tree)
    assert finder.cell_magic is not None
    assert finder.cell_magic.name == "time"
    assert finder.cell_magic.params == "-n1"


# ---- MagicFinder ----


def test_magic_finder_init():
    finder = MagicFinder()
    assert isinstance(finder.magics, dict)
    assert len(finder.magics) == 0


def test_magic_finder_visit_assign_getoutput():
    src = "x = get_ipython().getoutput('ls')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "!ls"


def test_magic_finder_visit_assign_run_line_magic_no_extra_args():
    src = "env = get_ipython().run_line_magic('env', '')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "%env"


def test_magic_finder_visit_assign_run_line_magic_with_extra_args():
    src = "env = get_ipython().run_line_magic('env', 'MY_VAR')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "%env MY_VAR"


def test_magic_finder_visit_assign_unknown_attr_raises():
    # run_cell_magic as an assign value triggers AssertionError
    src = "x = get_ipython().run_cell_magic('time', '', 'foo()\\n')"
    tree = ast.parse(src)
    finder = MagicFinder()
    with pytest.raises(AssertionError):
        finder.visit(tree)


def test_magic_finder_visit_expr_system():
    src = "get_ipython().system('ls')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "!ls"


def test_magic_finder_visit_expr_getoutput():
    src = "get_ipython().getoutput('ls')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "!!ls"


def test_magic_finder_visit_expr_run_line_magic_pinfo():
    src = "get_ipython().run_line_magic('pinfo', 'ls')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "?ls"


def test_magic_finder_visit_expr_run_line_magic_pinfo2():
    src = "get_ipython().run_line_magic('pinfo2', 'ls')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "??ls"


def test_magic_finder_visit_expr_run_line_magic_other_with_args():
    src = "get_ipython().run_line_magic('matplotlib', 'inline')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "%matplotlib inline"


def test_magic_finder_visit_expr_run_line_magic_other_no_args():
    src = "get_ipython().run_line_magic('matplotlib', '')"
    tree = ast.parse(src)
    finder = MagicFinder()
    finder.visit(tree)
    assert 1 in finder.magics
    assert finder.magics[1][0].magic == "%matplotlib"


def test_magic_finder_visit_expr_unsupported_attr_raises():
    # run_cell_magic in an Expr position triggers NothingChanged
    src = "get_ipython().run_cell_magic('time', '', 'foo()\\n')"
    tree = ast.parse(src)
    finder = MagicFinder()
    with pytest.raises(NothingChanged):
        finder.visit(tree)


# ---- validate_cell ----


def test_validate_cell_raises_for_transformed_magic():
    src = "get_ipython().system('ls')\n"
    with pytest.raises(NothingChanged):
        validate_cell(src, Mode())


def test_validate_cell_raises_for_non_python_cell_magic():
    src = "%%bash\nls\n"
    with pytest.raises(NothingChanged):
        validate_cell(src, Mode())


def test_validate_cell_passes_for_python_cell_magic_time():
    src = "%%time\nfoo()\n"
    # Should not raise
    validate_cell(src, Mode())


def test_validate_cell_passes_for_normal_python():
    src = "x = 1\n"
    # Should not raise
    validate_cell(src, Mode())


def test_validate_cell_passes_for_python3_cell_magic():
    src = "%%python3\nx = 1\n"
    validate_cell(src, Mode())


def test_validate_cell_raises_for_run_line_magic():
    src = "get_ipython().run_line_magic('matplotlib', 'inline')\n"
    with pytest.raises(NothingChanged):
        validate_cell(src, Mode())


# ---- unmask_cell ----


def test_unmask_cell_no_replacements():
    src = "x = 1\n"
    assert unmask_cell(src, []) == src


def test_unmask_cell_single_replacement():
    mask = 'b"abc123"'
    original = "%matplotlib inline"
    src = f"{mask}\nfoo = bar\n"
    replacements = [Replacement(mask=mask, src=original)]
    result = unmask_cell(src, replacements)
    assert result == f"{original}\nfoo = bar\n"


def test_unmask_cell_raises_if_mask_not_found():
    mask = 'b"abc123"'
    src = "x = 1\n"
    replacements = [Replacement(mask=mask, src="%matplotlib")]
    with pytest.raises(NothingChanged):
        unmask_cell(src, replacements)


def test_unmask_cell_raises_if_mask_appears_multiple_times():
    mask = 'b"abc123"'
    src = f"{mask}\n{mask}\n"
    replacements = [Replacement(mask=mask, src="%matplotlib")]
    with pytest.raises(NothingChanged):
        unmask_cell(src, replacements)


# ---- get_token ----


def test_get_token_returns_correct_length():
    magic = "%matplotlib inline"
    src = "x = 1\n"
    token = get_token(src, magic)
    assert len(token) == len(magic)


def test_get_token_not_in_src():
    magic = "%matplotlib"
    src = "x = 1\n"
    token = get_token(src, magic)
    assert token not in src


def test_get_token_not_in_existing_tokens():
    magic = "%matplotlib"
    src = "x = 1\n"
    existing = {"some_existing_token_abc"}
    token = get_token(src, magic, existing)
    assert token not in existing


def test_get_token_retries_when_collision_in_src():
    # Cover while-loop body (lines 222-223): first token collides with src
    magic = "%matplotlib"
    collision_token = "x" * len(magic)
    unique_token = "y" * len(magic)
    src = collision_token  # first generated token is already present in src
    with patch("black.handle_ipynb_magics.create_token") as mock_create:
        mock_create.side_effect = [collision_token, unique_token]
        token = get_token(src, magic)
    assert token == unique_token
    assert mock_create.call_count == 2


def test_get_token_raises_after_100_retries():
    # Cover lines 224-225: AssertionError after > 100 retries
    magic = "%matplotlib"
    collision_token = "x" * len(magic)
    src = collision_token  # every generated token collides
    with patch("black.handle_ipynb_magics.create_token") as mock_create:
        mock_create.return_value = collision_token
        with pytest.raises(AssertionError, match="INTERNAL ERROR"):
            get_token(src, magic)


# ---- replace_cell_magics ----


def test_replace_cell_magics_no_magic():
    src = "x = 1\n"
    result_src, replacements = replace_cell_magics(src)
    assert result_src == src
    assert replacements == []


def test_replace_cell_magics_with_magic():
    src = "get_ipython().run_cell_magic('time', '', 'foo()\\n')\n"
    result_src, replacements = replace_cell_magics(src)
    assert len(replacements) == 1
    assert replacements[0].src == "%%time"


def test_replace_cell_magics_with_params():
    src = "get_ipython().run_cell_magic('time', '-n1', 'foo()\\n')\n"
    result_src, replacements = replace_cell_magics(src)
    assert len(replacements) == 1
    assert replacements[0].src == "%%time -n1"
    assert replacements[0].mask in result_src


# ---- replace_magics ----


def test_replace_magics_no_magic():
    src = "x = 1\n"
    result_src, replacements = replace_magics(src)
    assert result_src == src
    assert replacements == []


def test_replace_magics_with_system():
    src = "get_ipython().system('ls')\n"
    result_src, replacements = replace_magics(src)
    assert len(replacements) == 1
    assert replacements[0].src == "!ls"


def test_replace_magics_with_line_magic():
    src = "get_ipython().run_line_magic('matplotlib', 'inline')\n"
    result_src, replacements = replace_magics(src)
    assert len(replacements) == 1
    assert replacements[0].src == "%matplotlib inline"


def test_replace_magics_mask_replaces_original():
    src = "get_ipython().system('ls')\n"
    result_src, replacements = replace_magics(src)
    assert replacements[0].mask in result_src
    assert "get_ipython" not in result_src


# ---- jupyter_dependencies_are_installed ----


def test_jupyter_dependencies_installed_both_present():
    jupyter_dependencies_are_installed.cache_clear()
    with patch("black.handle_ipynb_magics.find_spec", return_value=MagicMock()):
        result = jupyter_dependencies_are_installed(warn=False)
    assert result is True
    jupyter_dependencies_are_installed.cache_clear()


def test_jupyter_dependencies_not_installed_no_warn():
    jupyter_dependencies_are_installed.cache_clear()
    with patch("black.handle_ipynb_magics.find_spec", return_value=None):
        result = jupyter_dependencies_are_installed(warn=False)
    assert result is False
    jupyter_dependencies_are_installed.cache_clear()


def test_jupyter_dependencies_not_installed_with_warn():
    jupyter_dependencies_are_installed.cache_clear()
    with patch("black.handle_ipynb_magics.find_spec", return_value=None):
        with patch("black.handle_ipynb_magics.out") as mock_out:
            result = jupyter_dependencies_are_installed(warn=True)
    assert result is False
    mock_out.assert_called_once()
    jupyter_dependencies_are_installed.cache_clear()


# ---- remove_trailing_semicolon ----


def test_remove_trailing_semicolon_no_semicolon():
    src = "x = 1\n"
    result_src, has_semicolon = remove_trailing_semicolon(src)
    assert result_src == src
    assert has_semicolon is False


def test_remove_trailing_semicolon_with_semicolon():
    src = "x = 1;\n"
    result_src, has_semicolon = remove_trailing_semicolon(src)
    assert has_semicolon is True
    assert ";" not in result_src


def test_remove_trailing_semicolon_with_comment_after():
    src = "x = 1  # comment\n"
    result_src, has_semicolon = remove_trailing_semicolon(src)
    assert has_semicolon is False
    assert result_src == src


def test_remove_trailing_semicolon_multiline():
    src = "x = 1\ny = 2;\n"
    result_src, has_semicolon = remove_trailing_semicolon(src)
    assert has_semicolon is True
    assert ";" not in result_src


# ---- put_trailing_semicolon_back ----


def test_put_trailing_semicolon_back_false_returns_unchanged():
    src = "x = 1\n"
    result = put_trailing_semicolon_back(src, False)
    assert result == src


def test_put_trailing_semicolon_back_true_adds_semicolon():
    src = "x = 1\n"
    result = put_trailing_semicolon_back(src, True)
    assert ";" in result


def test_put_trailing_semicolon_back_roundtrip():
    original = "x = 1;\n"
    src_no_semi, had_semi = remove_trailing_semicolon(original)
    assert had_semi is True
    restored = put_trailing_semicolon_back(src_no_semi, had_semi)
    assert ";" in restored


# ---- mask_cell ----


def test_mask_cell_valid_python_no_change():
    # Valid Python: early return without masking
    src = "x = 1\n"
    result_src, replacements = mask_cell(src)
    assert result_src == src
    assert replacements == []


def test_mask_cell_valid_python_with_expression():
    src = "'foo'\n"
    result_src, replacements = mask_cell(src)
    assert result_src == src
    assert replacements == []


def test_mask_cell_ipython_magic():
    # %matplotlib inline is invalid Python syntax, requires masking
    src = "%matplotlib inline\n"
    result_src, replacements = mask_cell(src)
    assert len(replacements) >= 1
    assert any(r.src.startswith("%") for r in replacements)


def test_mask_cell_system_magic():
    src = "!ls\n"
    result_src, replacements = mask_cell(src)
    assert len(replacements) >= 1
    assert any(r.src.startswith("!") for r in replacements)
