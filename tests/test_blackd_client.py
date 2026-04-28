"""Tests for blackd.client module."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import black
from blackd.client import BlackDClient, _DEFAULT_HEADERS


class TestBlackDClientInit:
    def test_default_initialization(self) -> None:
        """Test that defaults are set correctly."""
        client = BlackDClient()
        assert client.url == "http://localhost:9090"
        assert client.headers == _DEFAULT_HEADERS

    def test_custom_url(self) -> None:
        """Test that a custom URL is set."""
        client = BlackDClient(url="http://example.com:8080")
        assert client.url == "http://example.com:8080"

    def test_line_length_sets_header(self) -> None:
        """Test that line_length sets the X-Line-Length header."""
        client = BlackDClient(line_length=79)
        assert client.headers["X-Line-Length"] == "79"

    def test_line_length_none_does_not_set_header(self) -> None:
        """Test that None line_length does not set the header."""
        client = BlackDClient(line_length=None)
        assert "X-Line-Length" not in client.headers

    def test_skip_source_first_line_sets_header(self) -> None:
        """Test that skip_source_first_line=True sets the header."""
        client = BlackDClient(skip_source_first_line=True)
        assert client.headers["X-Skip-Source-First-Line"] == "yes"

    def test_skip_source_first_line_false_does_not_set_header(self) -> None:
        """Test that skip_source_first_line=False does not set the header."""
        client = BlackDClient(skip_source_first_line=False)
        assert "X-Skip-Source-First-Line" not in client.headers

    def test_skip_string_normalization_sets_header(self) -> None:
        """Test that skip_string_normalization=True sets the header."""
        client = BlackDClient(skip_string_normalization=True)
        assert client.headers["X-Skip-String-Normalization"] == "yes"

    def test_skip_string_normalization_false_does_not_set_header(self) -> None:
        """Test that skip_string_normalization=False does not set the header."""
        client = BlackDClient(skip_string_normalization=False)
        assert "X-Skip-String-Normalization" not in client.headers

    def test_skip_magic_trailing_comma_sets_header(self) -> None:
        """Test that skip_magic_trailing_comma=True sets the header."""
        client = BlackDClient(skip_magic_trailing_comma=True)
        assert client.headers["X-Skip-Magic-Trailing-Comma"] == "yes"

    def test_skip_magic_trailing_comma_false_does_not_set_header(self) -> None:
        """Test that skip_magic_trailing_comma=False does not set the header."""
        client = BlackDClient(skip_magic_trailing_comma=False)
        assert "X-Skip-Magic-Trailing-Comma" not in client.headers

    def test_preview_sets_header(self) -> None:
        """Test that preview=True sets the X-Preview header."""
        client = BlackDClient(preview=True)
        assert client.headers["X-Preview"] == "yes"

    def test_preview_false_does_not_set_header(self) -> None:
        """Test that preview=False does not set the X-Preview header."""
        client = BlackDClient(preview=False)
        assert "X-Preview" not in client.headers

    def test_fast_sets_header(self) -> None:
        """Test that fast=True sets the X-Fast-Or-Safe header."""
        client = BlackDClient(fast=True)
        assert client.headers["X-Fast-Or-Safe"] == "fast"

    def test_fast_false_does_not_set_header(self) -> None:
        """Test that fast=False does not set the X-Fast-Or-Safe header."""
        client = BlackDClient(fast=False)
        assert "X-Fast-Or-Safe" not in client.headers

    def test_python_variant_sets_header(self) -> None:
        """Test that python_variant sets the X-Python-Variant header."""
        client = BlackDClient(python_variant="py38")
        assert client.headers["X-Python-Variant"] == "py38"

    def test_python_variant_none_does_not_set_header(self) -> None:
        """Test that None python_variant does not set the header."""
        client = BlackDClient(python_variant=None)
        assert "X-Python-Variant" not in client.headers

    def test_diff_sets_header(self) -> None:
        """Test that diff=True sets the X-Diff header."""
        client = BlackDClient(diff=True)
        assert client.headers["X-Diff"] == "yes"

    def test_diff_false_does_not_set_header(self) -> None:
        """Test that diff=False does not set the X-Diff header."""
        client = BlackDClient(diff=False)
        assert "X-Diff" not in client.headers

    def test_custom_headers_are_merged(self) -> None:
        """Test that extra headers are merged into the headers dict."""
        client = BlackDClient(headers={"X-Custom": "value"})
        assert client.headers["X-Custom"] == "value"
        # Default Content-Type header should still be present
        assert "Content-Type" in client.headers

    def test_custom_headers_none_does_not_break(self) -> None:
        """Test that headers=None does not cause issues."""
        client = BlackDClient(headers=None)
        assert "Content-Type" in client.headers

    def test_default_headers_not_mutated(self) -> None:
        """Test that the module-level _DEFAULT_HEADERS dict is not mutated."""
        original = _DEFAULT_HEADERS.copy()
        BlackDClient(line_length=100)
        assert _DEFAULT_HEADERS == original

    def test_all_options(self) -> None:
        """Test combining all options."""
        client = BlackDClient(
            url="http://custom:1234",
            line_length=80,
            skip_source_first_line=True,
            skip_string_normalization=True,
            skip_magic_trailing_comma=True,
            preview=True,
            fast=True,
            python_variant="pyi",
            diff=True,
            headers={"X-Extra": "extra"},
        )
        assert client.url == "http://custom:1234"
        assert client.headers["X-Line-Length"] == "80"
        assert client.headers["X-Skip-Source-First-Line"] == "yes"
        assert client.headers["X-Skip-String-Normalization"] == "yes"
        assert client.headers["X-Skip-Magic-Trailing-Comma"] == "yes"
        assert client.headers["X-Preview"] == "yes"
        assert client.headers["X-Fast-Or-Safe"] == "fast"
        assert client.headers["X-Python-Variant"] == "pyi"
        assert client.headers["X-Diff"] == "yes"
        assert client.headers["X-Extra"] == "extra"


def _make_mock_response(status: int, text: str = "") -> MagicMock:
    """Helper to create a mock aiohttp response."""
    response = AsyncMock()
    response.status = status
    response.text = AsyncMock(return_value=text)
    return response


class TestBlackDClientFormatCode:
    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def _make_session(self, response: MagicMock) -> MagicMock:
        """Build a mock aiohttp.ClientSession that returns the given response."""
        ctx_response = MagicMock()
        ctx_response.__aenter__ = AsyncMock(return_value=response)
        ctx_response.__aexit__ = AsyncMock(return_value=False)

        ctx_session = MagicMock()
        ctx_session.__aenter__ = AsyncMock(return_value=MagicMock(post=MagicMock(return_value=ctx_response)))
        ctx_session.__aexit__ = AsyncMock(return_value=False)
        return ctx_session

    def test_format_code_already_formatted_returns_original(self) -> None:
        """Status 204 means the code was already well-formatted."""
        client = BlackDClient()
        code = "x = 1\n"
        response = _make_mock_response(204)
        session = self._make_session(response)

        with patch("aiohttp.ClientSession", return_value=session):
            result = self._run(client.format_code(code))

        assert result == code

    def test_format_code_formatted_returns_new_code(self) -> None:
        """Status 200 means formatting was applied."""
        client = BlackDClient()
        unformatted = "x=1\n"
        formatted = "x = 1\n"
        response = _make_mock_response(200, formatted)
        session = self._make_session(response)

        with patch("aiohttp.ClientSession", return_value=session):
            result = self._run(client.format_code(unformatted))

        assert result == formatted

    def test_format_code_syntax_error_raises_invalid_input(self) -> None:
        """Status 400 means the input has a syntax error."""
        client = BlackDClient()
        response = _make_mock_response(400, "cannot parse: syntax error")
        session = self._make_session(response)

        with patch("aiohttp.ClientSession", return_value=session):
            with pytest.raises(black.InvalidInput):
                self._run(client.format_code("def bad(:\n"))

    def test_format_code_server_error_raises_runtime_error(self) -> None:
        """Status 500 means an internal server error occurred."""
        client = BlackDClient()
        response = _make_mock_response(500, "internal error")
        session = self._make_session(response)

        with patch("aiohttp.ClientSession", return_value=session):
            with pytest.raises(RuntimeError, match="Error while formatting"):
                self._run(client.format_code("x = 1\n"))

    def test_format_code_unexpected_status_raises_runtime_error(self) -> None:
        """Unexpected status codes raise RuntimeError."""
        client = BlackDClient()
        response = _make_mock_response(418)
        session = self._make_session(response)

        with patch("aiohttp.ClientSession", return_value=session):
            with pytest.raises(RuntimeError, match="Unexpected response status code"):
                self._run(client.format_code("x = 1\n"))
