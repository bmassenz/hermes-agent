"""Conversation-loop integration for the profile-wide provider cooldown."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.provider_cooldown import (
    admit_provider_request,
    record_provider_cooldown,
)
from run_agent import AIAgent


def _response(text: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=[]),
                finish_reason="stop",
            )
        ],
        model="fallback-model",
        usage=None,
    )


def test_fresh_agent_skips_cooled_primary_before_network_and_uses_fallback(
    tmp_path,
    monkeypatch,
):
    """A circuit opened by another job must affect a newly constructed agent."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    assert record_provider_cooldown(
        "gemini",
        "gemini-3.6-flash-high",
        reason="billing",
    )

    with (
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            provider="gemini",
            model="gemini-3.6-flash-high",
            api_mode="chat_completions",
            api_key="depleted-key",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            fallback_model=[
                {
                    "provider": "openrouter",
                    "model": "anthropic/claude-sonnet-4.7",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_mode": "chat_completions",
                }
            ],
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )

    primary_client = MagicMock()
    agent.client = primary_client
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.tool_delay = 0
    agent._persist_session = lambda *args, **kwargs: None
    agent._save_trajectory = lambda *args, **kwargs: None
    network_providers = []

    def fake_api_call(_api_kwargs):
        network_providers.append(agent.provider)
        assert agent.provider == "openrouter"
        return _response("Recovered through fallback")

    agent._interruptible_api_call = fake_api_call
    fallback_client = MagicMock()
    fallback_client.base_url = "https://openrouter.ai/api/v1"
    fallback_client.api_key = "fallback-key"

    with (
        patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(fallback_client, "anthropic/claude-sonnet-4.7"),
        ) as resolve_fallback,
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("hello")

    assert result["completed"] is True
    assert result["final_response"] == "Recovered through fallback"
    assert network_providers == ["openrouter"]
    assert primary_client.chat.completions.create.call_count == 0
    resolve_fallback.assert_called_once()


def test_billing_failure_records_shared_cooldown_without_fallback(
    tmp_path,
    monkeypatch,
):
    """Recording must not depend on this particular job having a fallback."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with (
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            provider="gemini",
            model="gemini-3.6-flash-high",
            api_mode="chat_completions",
            api_key="depleted-key",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            fallback_model=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )

    class BillingError(Exception):
        status_code = 402

        def __str__(self):
            return "Payment required: prepaid credits are depleted"

    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.tool_delay = 0
    agent._api_max_retries = 1
    agent._persist_session = lambda *args, **kwargs: None
    agent._save_trajectory = lambda *args, **kwargs: None
    agent._interruptible_api_call = lambda _kwargs: (_ for _ in ()).throw(
        BillingError()
    )

    with patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation("hello")

    assert result["completed"] is False
    admission = admit_provider_request(
        "gemini",
        "another-gemini-model",
    )
    assert admission.allowed is False
    assert admission.reason == "billing"
