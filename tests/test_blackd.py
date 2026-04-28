"""Tests for blackd module."""
import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from multidict import CIMultiDict

import black
import blackd
from blackd import main
from blackd import (
    BLACK_VERSION_HEADER,
    DIFF_HEADER,
    ENABLE_UNSTABLE_FEATURE,
    FAST_OR_SAFE_HEADER,
    LINE_LENGTH_HEADER,
    PREVIEW,
    PROTOCOL_VERSION_HEADER,
    PYTHON_VARIANT_HEADER,
    SKIP_MAGIC_TRAILING_COMMA,
    SKIP_SOURCE_FIRST_LINE,
    SKIP_STRING_NORMALIZATION_HEADER,
    UNSTABLE,
    HeaderError,
    InvalidVariantHeader,
    executor,
    format_code,
    make_app,
    parse_mode,
    parse_python_variant_header,
)


# ---------------------------------------------------------------------------
# parse_python_variant_header
# ---------------------------------------------------------------------------


def test_parse_python_variant_header_pyi() -> None:
    pyi, versions = parse_python_variant_header("pyi")
    assert pyi is True
    assert versions == set()


def test_parse_python_variant_header_py3() -> None:
    pyi, versions = parse_python_variant_header("py3")
    assert pyi is False
    assert black.TargetVersion.PY33 in versions


def test_parse_python_variant_header_py38() -> None:
    pyi, versions = parse_python_variant_header("py3.8")
    assert pyi is False
    assert black.TargetVersion.PY38 in versions


def test_parse_python_variant_header_38_no_prefix() -> None:
    pyi, versions = parse_python_variant_header("3.8")
    assert pyi is False
    assert black.TargetVersion.PY38 in versions


def test_parse_python_variant_header_multiple_versions() -> None:
    pyi, versions = parse_python_variant_header("3.8,3.9")
    assert pyi is False
    assert black.TargetVersion.PY38 in versions
    assert black.TargetVersion.PY39 in versions


def test_parse_python_variant_header_invalid_major() -> None:
    with pytest.raises(InvalidVariantHeader, match="major version must be 2 or 3"):
        parse_python_variant_header("4.0")


def test_parse_python_variant_header_python2_minor() -> None:
    with pytest.raises(InvalidVariantHeader, match="Python 2 is not supported"):
        parse_python_variant_header("2.7")


def test_parse_python_variant_header_unsupported_minor() -> None:
    with pytest.raises(InvalidVariantHeader, match="is not supported"):
        parse_python_variant_header("3.1")


def test_parse_python_variant_header_invalid_format() -> None:
    with pytest.raises(InvalidVariantHeader):
        parse_python_variant_header("notaversion")


def test_parse_python_variant_header_major2_no_minor() -> None:
    # py2 with no minor: major=2, rest=[], minor defaults to 7
    # then tries PY27 which doesn't exist in TargetVersion -> KeyError -> InvalidVariantHeader
    with pytest.raises(InvalidVariantHeader):
        parse_python_variant_header("2")


def test_parse_python_variant_header_version_dotted_no_py_prefix() -> None:
    pyi, versions = parse_python_variant_header("3.10")
    assert black.TargetVersion.PY310 in versions


def test_parse_python_variant_header_py3_no_minor() -> None:
    # py3 with no minor defaults to minor=3 → PY33
    pyi, versions = parse_python_variant_header("py3")
    assert black.TargetVersion.PY33 in versions


# ---------------------------------------------------------------------------
# parse_mode
# ---------------------------------------------------------------------------


def test_parse_mode_defaults() -> None:
    headers: CIMultiDict = CIMultiDict()
    mode = parse_mode(headers)
    assert mode.line_length == black.DEFAULT_LINE_LENGTH
    assert not mode.is_pyi
    assert mode.target_versions == set()
    assert mode.string_normalization is True
    assert mode.magic_trailing_comma is True


def test_parse_mode_custom_line_length() -> None:
    headers: CIMultiDict = CIMultiDict({LINE_LENGTH_HEADER: "100"})
    mode = parse_mode(headers)
    assert mode.line_length == 100


def test_parse_mode_invalid_line_length() -> None:
    headers: CIMultiDict = CIMultiDict({LINE_LENGTH_HEADER: "notanumber"})
    with pytest.raises(HeaderError, match="Invalid line length header value"):
        parse_mode(headers)


def test_parse_mode_python_variant_pyi() -> None:
    headers: CIMultiDict = CIMultiDict({PYTHON_VARIANT_HEADER: "pyi"})
    mode = parse_mode(headers)
    assert mode.is_pyi is True


def test_parse_mode_python_variant_version() -> None:
    headers: CIMultiDict = CIMultiDict({PYTHON_VARIANT_HEADER: "3.8"})
    mode = parse_mode(headers)
    assert black.TargetVersion.PY38 in mode.target_versions


def test_parse_mode_invalid_python_variant() -> None:
    headers: CIMultiDict = CIMultiDict({PYTHON_VARIANT_HEADER: "4.0"})
    with pytest.raises(HeaderError, match="Invalid value for"):
        parse_mode(headers)


def test_parse_mode_skip_string_normalization() -> None:
    headers: CIMultiDict = CIMultiDict({SKIP_STRING_NORMALIZATION_HEADER: "true"})
    mode = parse_mode(headers)
    assert mode.string_normalization is False


def test_parse_mode_skip_magic_trailing_comma() -> None:
    headers: CIMultiDict = CIMultiDict({SKIP_MAGIC_TRAILING_COMMA: "true"})
    mode = parse_mode(headers)
    assert mode.magic_trailing_comma is False


def test_parse_mode_skip_source_first_line() -> None:
    headers: CIMultiDict = CIMultiDict({SKIP_SOURCE_FIRST_LINE: "true"})
    mode = parse_mode(headers)
    assert mode.skip_source_first_line is True


def test_parse_mode_preview() -> None:
    headers: CIMultiDict = CIMultiDict({PREVIEW: "true"})
    mode = parse_mode(headers)
    assert mode.preview is True


def test_parse_mode_unstable() -> None:
    headers: CIMultiDict = CIMultiDict({UNSTABLE: "true"})
    mode = parse_mode(headers)
    assert mode.unstable is True


def test_parse_mode_enable_unstable_feature_invalid() -> None:
    headers: CIMultiDict = CIMultiDict({ENABLE_UNSTABLE_FEATURE: "NOT_A_FEATURE"})
    with pytest.raises(HeaderError, match="Invalid value for"):
        parse_mode(headers)


def test_parse_mode_enable_unstable_feature_empty() -> None:
    # Empty string should not raise
    headers: CIMultiDict = CIMultiDict({ENABLE_UNSTABLE_FEATURE: ""})
    mode = parse_mode(headers)
    assert isinstance(mode, black.FileMode)


# ---------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------


def test_executor_returns_process_pool_executor() -> None:
    ex = executor()
    assert isinstance(ex, ProcessPoolExecutor)


# ---------------------------------------------------------------------------
# make_app
# ---------------------------------------------------------------------------


def test_make_app_returns_app() -> None:
    from aiohttp import web

    app = make_app()
    assert isinstance(app, web.Application)


def test_make_app_with_cors_origins() -> None:
    from aiohttp import web

    app = make_app(cors_allow_origins=("http://localhost:3000",))
    assert isinstance(app, web.Application)


def test_make_app_with_max_body_size() -> None:
    from aiohttp import web

    app = make_app(max_body_size=1024)
    assert isinstance(app, web.Application)


# ---------------------------------------------------------------------------
# handle and format_code (via aiohttp test client)
# ---------------------------------------------------------------------------


def _run(coro):
    """Helper to run async coroutines in sync tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


def test_handle_via_test_server_nothing_changed() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            # Already-formatted code returns 204
            resp = await client.post("/", data=b"x = 1 + 1\n", headers={})
            assert resp.status == 204

    _run(_test())


def test_handle_protocol_version_unsupported() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"x = 1\n",
                headers={PROTOCOL_VERSION_HEADER: "2"},
            )
            assert resp.status == 501

    _run(_test())


def test_handle_invalid_line_length_header() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"x = 1\n",
                headers={LINE_LENGTH_HEADER: "notanumber"},
            )
            assert resp.status == 400

    _run(_test())


def test_handle_fast_header() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"x = 1 + 1\n",
                headers={FAST_OR_SAFE_HEADER: "fast"},
            )
            assert resp.status == 204

    _run(_test())


def test_handle_diff_header() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"x = 1+1\n",
                headers={DIFF_HEADER: "true"},
            )
            assert resp.status == 200
            text = await resp.text()
            assert "---" in text or "+++" in text

    _run(_test())


def test_handle_skip_source_first_line() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"# first line\nx = 1 + 1\n",
                headers={SKIP_SOURCE_FIRST_LINE: "true"},
            )
            # 204: nothing changed; 200: reformatted
            assert resp.status in (200, 204)

    _run(_test())


def test_handle_invalid_python_code() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/",
                data=b"def (\n",
                headers={},
            )
            assert resp.status == 400

    _run(_test())


def test_handle_version_header_in_response() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/", data=b"x = 1 + 1\n", headers={})
            # 204 responses also have the version header
            assert BLACK_VERSION_HEADER in resp.headers

    _run(_test())


def test_handle_reformatted_code() -> None:
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/", data=b"x=1\n", headers={})
            assert resp.status == 200
            text = await resp.text()
            assert "x = 1" in text

    _run(_test())


# ---------------------------------------------------------------------------
# format_code direct tests
# ---------------------------------------------------------------------------


def test_format_code_basic() -> None:
    async def _test():
        ex = ThreadPoolExecutor(max_workers=1)
        sem = asyncio.BoundedSemaphore(1)
        mode = black.FileMode()
        then = datetime.now(timezone.utc)

        result = await format_code(
            req_str="x=1\n",
            fast=True,
            mode=mode,
            then=then,
            only_diff=False,
            executor=ex,
            executor_semaphore=sem,
        )
        assert "x = 1" in result
        ex.shutdown(wait=False)

    _run(_test())


def test_format_code_diff_mode() -> None:
    async def _test():
        ex = ThreadPoolExecutor(max_workers=1)
        sem = asyncio.BoundedSemaphore(1)
        mode = black.FileMode()
        then = datetime.now(timezone.utc)

        result = await format_code(
            req_str="x=1\n",
            fast=True,
            mode=mode,
            then=then,
            only_diff=True,
            executor=ex,
            executor_semaphore=sem,
        )
        assert "---" in result or "+++" in result
        ex.shutdown(wait=False)

    _run(_test())


# ---------------------------------------------------------------------------
# patched_main
# ---------------------------------------------------------------------------


def test_patched_main_is_callable() -> None:
    # Just verify it's importable and callable without running the server
    from blackd import patched_main

    assert callable(patched_main)


# ---------------------------------------------------------------------------
# handle: uncovered exception branches (lines 209-215)
# ---------------------------------------------------------------------------


def test_handle_source_ast_parse_error() -> None:
    """Line 209-210: SourceASTParseError should return 400."""
    from unittest.mock import AsyncMock, patch

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            with patch(
                "blackd.format_code",
                new=AsyncMock(side_effect=black.SourceASTParseError("ast mismatch")),
            ):
                resp = await client.post("/", data=b"x=1\n", headers={})
                assert resp.status == 400
                text = await resp.text()
                assert "ast mismatch" in text

    _run(_test())


def test_handle_http_exception_reraised() -> None:
    """Lines 211-212: web.HTTPException should be re-raised (not swallowed)."""
    from unittest.mock import AsyncMock, patch

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            with patch(
                "blackd.format_code",
                new=AsyncMock(side_effect=web.HTTPNotFound()),
            ):
                # aiohttp converts the re-raised HTTPException into a proper response
                resp = await client.post("/", data=b"x=1\n", headers={})
                assert resp.status == 404

    _run(_test())


def test_handle_generic_exception_returns_500() -> None:
    """Lines 213-215: unexpected Exception should return 500."""
    from unittest.mock import AsyncMock, patch

    from aiohttp.test_utils import TestClient, TestServer

    async def _test():
        app = make_app()
        async with TestClient(TestServer(app)) as client:
            with patch(
                "blackd.format_code",
                new=AsyncMock(side_effect=RuntimeError("unexpected failure")),
            ):
                resp = await client.post("/", data=b"x=1\n", headers={})
                assert resp.status == 500
                text = await resp.text()
                assert "unexpected failure" in text

    _run(_test())


# ---------------------------------------------------------------------------
# main (lines 102-108, 117-118)
# ---------------------------------------------------------------------------


def test_main_runs_server_and_closes_loop() -> None:
    """Lines 102-108, 117-118: main configures logging, creates app, runs server, closes loop."""
    from click.testing import CliRunner

    mock_loop = MagicMock()
    mock_loop.is_closed.return_value = False

    with patch("blackd.logging.basicConfig") as mock_basicconfig, patch(
        "blackd.make_app"
    ) as mock_make_app, patch("blackd.black.out") as mock_out, patch(
        "blackd.maybe_use_uvloop", return_value=mock_loop
    ), patch(
        "blackd.web.run_app"
    ) as mock_run_app:
        runner = CliRunner()
        result = runner.invoke(main, ["--bind-host", "127.0.0.1", "--bind-port", "9999"])

        assert result.exit_code == 0
        mock_basicconfig.assert_called_once_with(level=logging.INFO)
        mock_make_app.assert_called_once()
        mock_out.assert_called_once()
        mock_run_app.assert_called_once()
        # Loop not yet closed → loop.close() must be called
        mock_loop.is_closed.assert_called_once()
        mock_loop.close.assert_called_once()


def test_main_skips_close_when_loop_already_closed() -> None:
    """Lines 117-118: main skips loop.close() when the loop is already closed."""
    from click.testing import CliRunner

    mock_loop = MagicMock()
    mock_loop.is_closed.return_value = True

    with patch("blackd.logging.basicConfig"), patch("blackd.make_app"), patch(
        "blackd.black.out"
    ), patch("blackd.maybe_use_uvloop", return_value=mock_loop), patch(
        "blackd.web.run_app"
    ):
        runner = CliRunner()
        result = runner.invoke(main, [])

        assert result.exit_code == 0
        mock_loop.is_closed.assert_called_once()
        mock_loop.close.assert_not_called()


def test_main_passes_cors_origins_and_max_body_size() -> None:
    """Lines 103: make_app is called with the correct cors_allow_origins and max_body_size."""
    from click.testing import CliRunner

    mock_loop = MagicMock()
    mock_loop.is_closed.return_value = True

    with patch("blackd.logging.basicConfig"), patch(
        "blackd.make_app"
    ) as mock_make_app, patch("blackd.black.out"), patch(
        "blackd.maybe_use_uvloop", return_value=mock_loop
    ), patch(
        "blackd.web.run_app"
    ):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "--cors-allow-origin",
                "http://example.com",
                "--max-body-size",
                "2048",
            ],
        )

        assert result.exit_code == 0
        mock_make_app.assert_called_once_with(
            cors_allow_origins=("http://example.com",),
            max_body_size=2048,
        )
