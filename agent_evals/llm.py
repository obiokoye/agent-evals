"""LLM provider configuration (all OpenAI-compatible) with a demo-mode fallback.

Switch providers by changing LLM_PROVIDER in .env. The agent and the judge
can use different models: JUDGE_MODEL lets you grade a cheap agent model with
a stronger judge, which is common practice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str | None
    key_env: str
    default_model: str


PROVIDERS: dict[str, Provider] = {
    # Free tier: https://aistudio.google.com/apikey
    "gemini": Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    # Free tier: https://console.groq.com/keys
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openai": Provider("openai", None, "OPENAI_API_KEY", "gpt-4o-mini"),
    "anthropic": Provider("anthropic", "https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", "claude-haiku-4-5"),
}


@dataclass
class LLMConfig:
    client: Any
    agent_model: str
    judge_model: str
    provider: str
    demo: bool


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def make_config(force_demo: bool = False) -> LLMConfig:
    """Real client when a key is set; scripted FakeLLM when DEMO_MODE=true or no key is found."""
    name = os.getenv("LLM_PROVIDER", "gemini").lower()
    if name not in PROVIDERS:
        raise SystemExit(f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(PROVIDERS)}")
    provider = PROVIDERS[name]
    api_key = os.getenv(provider.key_env, "").strip()

    if force_demo or _truthy(os.getenv("DEMO_MODE")) or not api_key:
        from .demo import demo_client

        return LLMConfig(demo_client(), "demo-agent", "demo-judge", "demo", True)

    from openai import OpenAI

    model = os.getenv("LLM_MODEL", provider.default_model)
    return LLMConfig(
        client=OpenAI(api_key=api_key, base_url=provider.base_url),
        agent_model=model,
        judge_model=os.getenv("JUDGE_MODEL", model),
        provider=name,
        demo=False,
    )
