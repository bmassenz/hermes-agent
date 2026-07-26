"""Regression tests for the profile-wide provider cooldown circuit."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import provider_cooldown as cooldown


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _state(provider: str, *, requested_provider: str = "", base_url: str = ""):
    route_id = cooldown.canonical_provider_route(
        provider,
        base_url,
        requested_provider=requested_provider,
    )
    with cooldown._state_path(route_id).open(encoding="utf-8") as handle:
        return json.load(handle)


def test_cooldown_is_provider_wide_across_models(isolated_home):
    assert cooldown.record_provider_cooldown(
        "openai-codex",
        "gpt-5.6-sol",
        reason="rate_limit",
        now=100.0,
    )

    admission = cooldown.admit_provider_request(
        "openai-codex",
        "gpt-5.6-terra",
        now=101.0,
    )

    assert admission.allowed is False
    assert admission.reason == "rate_limit"
    assert admission.remaining == pytest.approx(899.0)


def test_expiry_allows_exactly_one_concurrent_half_open_request(isolated_home):
    assert cooldown.record_provider_cooldown(
        "gemini",
        "gemini-3.6-flash-high",
        reason="rate_limit",
        cooldown_seconds=10,
        now=100.0,
    )
    assert not cooldown.admit_provider_request("gemini", now=109.0).allowed

    def admit_once(_):
        return cooldown.admit_provider_request(
            "gemini",
            "gemini-3.6-flash-high",
            now=111.0,
            probe_lease_seconds=30,
        )

    with ThreadPoolExecutor(max_workers=12) as executor:
        admissions = list(executor.map(admit_once, range(24)))

    allowed = [item for item in admissions if item.allowed]
    assert len(allowed) == 1
    assert allowed[0].probe_id
    assert all(item.remaining == pytest.approx(30.0) for item in admissions if not item.allowed)


def test_successful_half_open_probe_clears_exact_generation(isolated_home):
    generation = cooldown.record_provider_cooldown(
        "openai-codex",
        "gpt-5.6-sol",
        reason="rate_limit",
        cooldown_seconds=10,
        now=100.0,
    )
    probe = cooldown.admit_provider_request(
        "openai-codex",
        "gpt-5.6-sol",
        now=111.0,
    )

    assert probe.allowed is True
    assert probe.generation == generation
    assert probe.probe_id
    assert cooldown.clear_provider_cooldown(
        "openai-codex",
        "gpt-5.6-sol",
        probe_id=probe.probe_id,
        generation=probe.generation,
        success_started_at=111.0,
    ) is True

    normal = cooldown.admit_provider_request(
        "openai-codex",
        "gpt-5.6-terra",
        now=112.0,
    )
    assert normal.allowed is True
    assert normal.probe_id is None


def test_stale_success_cannot_clear_a_newer_failure(isolated_home):
    generation_one = cooldown.record_provider_cooldown(
        "anthropic",
        "claude-opus-5",
        reason="rate_limit",
        cooldown_seconds=10,
        now=100.0,
    )
    probe = cooldown.admit_provider_request(
        "anthropic",
        "claude-opus-5",
        now=111.0,
    )
    assert probe.allowed and probe.generation == generation_one

    generation_two = cooldown.record_provider_cooldown(
        "anthropic",
        "claude-opus-5",
        reason="billing",
        now=112.0,
    )
    assert generation_two != generation_one

    assert cooldown.clear_provider_cooldown(
        "anthropic",
        "claude-opus-5",
        probe_id=probe.probe_id,
        generation=probe.generation,
        success_started_at=111.0,
    ) is False
    assert not cooldown.admit_provider_request(
        "anthropic",
        "claude-sonnet-5",
        now=113.0,
    ).allowed


def test_named_custom_primary_and_fallback_share_identity(
    isolated_home,
    monkeypatch,
):
    monkeypatch.setattr(
        cooldown,
        "_named_custom_provider",
        lambda value: value in {"google-antigravity", "backup-antigravity"},
    )

    import agent.credential_pool as credential_pool

    monkeypatch.setattr(
        credential_pool,
        "get_custom_provider_pool_key",
        lambda _base_url, provider_name=None: (
            f"custom:{provider_name}" if provider_name else None
        ),
    )
    base_url = "http://127.0.0.1:9999/v1"

    primary = cooldown.canonical_provider_route(
        "custom",
        base_url,
        requested_provider="google-antigravity",
    )
    fallback = cooldown.canonical_provider_route(
        "google-antigravity",
        base_url,
        requested_provider="google-antigravity",
    )
    other = cooldown.canonical_provider_route(
        "backup-antigravity",
        base_url,
        requested_provider="backup-antigravity",
    )

    assert primary == fallback == "custom:google-antigravity"
    assert other == "custom:backup-antigravity"
    assert other != primary


def test_anonymous_custom_endpoints_are_isolated_without_persisting_raw_urls(
    isolated_home,
):
    first_url = "https://first.example.test/v1?api_key=first-secret"
    second_url = "https://second.example.test/v1?api_key=second-secret"
    first_route = cooldown.canonical_provider_route("custom", first_url)
    second_route = cooldown.canonical_provider_route("custom", second_url)

    assert first_route != second_route
    assert first_url not in first_route
    assert second_url not in second_route
    assert cooldown.record_provider_cooldown(
        "custom",
        "first-model",
        first_url,
        reason="rate_limit",
        now=100.0,
    )

    assert not cooldown.admit_provider_request(
        "custom",
        "another-model",
        first_url,
        now=101.0,
    ).allowed
    assert cooldown.admit_provider_request(
        "custom",
        "another-model",
        second_url,
        now=101.0,
    ).allowed

    persisted = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (isolated_home / "rate_limits" / "providers").glob("*.json")
    )
    assert first_url not in persisted
    assert "first-secret" not in persisted
    assert second_url not in persisted
    assert "second-secret" not in persisted


def test_permanent_auth_requires_explicit_reset(isolated_home):
    assert cooldown.record_provider_cooldown(
        "openai-codex",
        "gpt-5.6-sol",
        reason="auth_permanent",
        now=100.0,
    )

    much_later = cooldown.admit_provider_request(
        "openai-codex",
        "gpt-5.6-sol",
        now=10_000_000.0,
    )
    assert much_later.allowed is False
    assert much_later.permanent is True
    assert cooldown.reset_provider_cooldown("openai-codex") is True
    assert cooldown.admit_provider_request(
        "openai-codex",
        "gpt-5.6-sol",
        now=10_000_001.0,
    ).allowed


@pytest.mark.parametrize(
    ("metadata", "expected_deadline"),
    [
        ({"retry_after": 30}, 130.0),
        ({"reset_at": 145.0}, 145.0),
    ],
)
def test_provider_reset_metadata_overrides_fixed_default(
    isolated_home,
    metadata,
    expected_deadline,
):
    assert cooldown.record_provider_cooldown(
        "gemini",
        "gemini-3.6-flash-high",
        reason="rate_limit",
        now=100.0,
        **metadata,
    )

    state = _state("gemini")
    assert state["cooldown_until"] == pytest.approx(expected_deadline)
    assert "retry_after" not in state
    assert not cooldown.admit_provider_request(
        "gemini",
        now=expected_deadline - 1,
    ).allowed
    assert cooldown.admit_provider_request(
        "gemini",
        now=expected_deadline + 1,
    ).allowed


@pytest.mark.parametrize(
    "reason",
    ["upstream_rate_limit", "overloaded", "timeout", "server_error"],
)
def test_transient_or_upstream_errors_do_not_create_state(
    isolated_home,
    reason,
):
    assert cooldown.record_provider_cooldown(
        "openrouter",
        "some-model",
        reason=reason,
        now=100.0,
    ) is None
    state_dir = isolated_home / "rate_limits" / "providers"
    assert not state_dir.exists() or not list(state_dir.glob("*.json"))


def test_state_isolated_by_profile(isolated_home, tmp_path, monkeypatch):
    assert cooldown.record_provider_cooldown(
        "anthropic",
        reason="billing",
        now=100.0,
    )
    assert not cooldown.admit_provider_request("anthropic", now=101.0).allowed

    other_home = tmp_path / "other-profile"
    monkeypatch.setenv("HERMES_HOME", str(other_home))
    assert cooldown.admit_provider_request("anthropic", now=101.0).allowed
