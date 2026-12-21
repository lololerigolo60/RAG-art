"""Relative ddgs hrefs ("/go/v1/<token>" from the brave/yandex backends) must be resolved
against known engine hosts before fetch_web_content hands them to requests.get, which
raises "Invalid URL ... No scheme supplied" on a bare path."""

import art_rag


def test_absolute_url_passes_through():
    assert art_rag._resolve_url_candidates("https://example.org/page") == ["https://example.org/page"]


def test_relative_url_gets_known_hosts():
    candidates = art_rag._resolve_url_candidates("/go/v1/ABC123")
    assert all(c.startswith("https://") for c in candidates)
    assert "/go/v1/ABC123" in candidates[0]
    assert len(candidates) >= 2