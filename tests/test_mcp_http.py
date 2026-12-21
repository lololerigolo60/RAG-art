"""The MCP HTTP server's auth and its startup notice (ISS-003, ISS-007).

Both live in art_rag_mcp.py and both are reached by every HTTP entry point:
`python art_rag.py mcp --transport http` and `art_rag.py gui --mcp-port`.
"""

import asyncio
import hmac

import art_rag_mcp


def _run_middleware(app, token, header):
    """Drive the ASGI middleware once and report the status it produced."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [(b"authorization", header)] if header else []}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"] if sent else None


async def _pass_through_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b""})


def _auth(token):
    return art_rag_mcp._BearerAuth(_pass_through_app, token)


def test_wrong_token_is_rejected_with_401():
    assert _run_middleware(_auth("s3cret"), "s3cret", b"Bearer wrong") == 401


def test_missing_header_is_rejected_with_401():
    assert _run_middleware(_auth("s3cret"), "s3cret", None) == 401


def test_correct_token_reaches_the_app():
    assert _run_middleware(_auth("s3cret"), "s3cret", b"Bearer s3cret") == 200


def test_token_comparison_is_constant_time(monkeypatch):
    """ISS-007: `!=` short-circuits on the first differing byte, which leaks the
    correct prefix through response timing. compare_digest does not."""
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(art_rag_mcp.hmac, "compare_digest", spy)
    assert _run_middleware(_auth("s3cret"), "s3cret", b"Bearer s3crxt") == 401
    assert calls, "the middleware compared the token without hmac.compare_digest"


def test_startup_notice_warns_when_no_token_is_set():
    """ISS-003: an unauthenticated endpoint must say so before someone relies on it."""
    notice = art_rag_mcp.startup_notice("127.0.0.1", 8765, "")
    assert "http://127.0.0.1:8765/mcp" in notice
    assert "ART_RAG_MCP_TOKEN" in notice
    assert "Avertissement" in notice


def test_startup_notice_does_not_warn_when_a_token_is_set():
    notice = art_rag_mcp.startup_notice("127.0.0.1", 8765, "s3cret")
    assert "jeton requis" in notice
    assert "Avertissement" not in notice