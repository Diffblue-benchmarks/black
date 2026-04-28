"""Tests for blackd.middlewares module."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.web_response import StreamResponse

from blackd.middlewares import cors


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def make_request(
    method: str = "POST",
    headers: dict | None = None,
) -> MagicMock:
    req = MagicMock(spec=web.Request)
    req.method = method
    _headers = headers or {}
    headers_mock = MagicMock()
    headers_mock.get = lambda key, default=None: _headers.get(key, default)
    headers_mock.__contains__ = lambda self, key: key in _headers
    req.headers = headers_mock
    return req


class TestCorsMiddleware:
    def _make_handler(self, response=None):
        """Return an async handler that returns a simple response."""
        if response is None:
            resp = web.Response(status=200, text="ok")
        else:
            resp = response
        return AsyncMock(return_value=resp)

    def test_cors_returns_middleware(self) -> None:
        """cors() should return a middleware callable."""
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=["http://example.com"],
            expose_headers=[],
        )
        assert callable(impl)

    def test_no_origin_passes_through(self) -> None:
        """Request without Origin header should pass through to handler."""
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=["http://example.com"],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(headers={})

        result = run(impl(request, handler))

        handler.assert_called_once_with(request)
        assert result.status == 200

    def test_forbidden_origin_returns_403(self) -> None:
        """Request with disallowed Origin should get 403."""
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=["http://example.com"],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(headers={"Origin": "http://evil.com"})

        result = run(impl(request, handler))

        assert result.status == 403
        handler.assert_not_called()

    def test_allowed_origin_sets_header(self) -> None:
        """Allowed origin should add Access-Control-Allow-Origin header."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=[origin],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(headers={"Origin": origin})

        result = run(impl(request, handler))

        assert result.headers["Access-Control-Allow-Origin"] == origin

    def test_expose_headers_added_when_non_empty(self) -> None:
        """Expose-Headers should be set when expose_headers is non-empty."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=[origin],
            expose_headers=["X-Expose-1", "X-Expose-2"],
        )
        handler = self._make_handler()
        request = make_request(headers={"Origin": origin})

        result = run(impl(request, handler))

        assert result.headers["Access-Control-Expose-Headers"] == "X-Expose-1, X-Expose-2"

    def test_expose_headers_not_set_when_empty(self) -> None:
        """Expose-Headers should not be set when expose_headers is empty."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=[origin],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(headers={"Origin": origin})

        result = run(impl(request, handler))

        assert "Access-Control-Expose-Headers" not in result.headers

    def test_options_request_sets_allow_headers_and_methods(self) -> None:
        """OPTIONS request with Origin should get CORS allow headers/methods."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom", "Content-Type"],
            allow_origins=[origin],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(method="OPTIONS", headers={"Origin": origin})

        result = run(impl(request, handler))

        assert result.headers["Access-Control-Allow-Headers"] == "X-Custom, Content-Type"
        assert result.headers["Access-Control-Allow-Methods"] == "OPTIONS, POST"

    def test_preflight_returns_empty_stream_response(self) -> None:
        """Preflight (OPTIONS + Access-Control-Request-Method) returns StreamResponse."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=[origin],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(
            method="OPTIONS",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
            },
        )

        result = run(impl(request, handler))

        # Preflight should NOT call the inner handler
        handler.assert_not_called()
        assert result.headers["Access-Control-Allow-Origin"] == origin
        assert result.headers["Access-Control-Allow-Methods"] == "OPTIONS, POST"

    def test_non_preflight_options_calls_handler(self) -> None:
        """OPTIONS without Access-Control-Request-Method header calls handler."""
        origin = "http://example.com"
        impl = cors(
            allow_headers=["X-Custom"],
            allow_origins=[origin],
            expose_headers=[],
        )
        handler = self._make_handler()
        request = make_request(method="OPTIONS", headers={"Origin": origin})

        run(impl(request, handler))

        handler.assert_called_once_with(request)
