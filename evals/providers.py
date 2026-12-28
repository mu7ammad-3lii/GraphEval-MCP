"""Free-tier LLM provider presets for live benchmarks.

Presets only describe endpoints and environment variable names; API keys are
always read from the environment (or ``.env``) and never stored in the repo.
Free rosters and limits change often, so verify model IDs and quotas in each
provider console before a run.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SAMBANOVA_BASE_URL = "https://api.sambanova.ai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"


class UnknownProviderError(ValueError):
    """Raised when a provider slug has no preset."""


class MissingAPIKeyError(ValueError):
    """Raised when the environment variable holding a provider key is empty."""


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """One OpenAI-compatible provider preset."""

    slug: str
    base_url: str | None
    key_env: str
    docs: str
    notes: str

    def resolve_base_url(self, env: Mapping[str, str] | None = None) -> str:
        """Return the preset endpoint, or ``LLM_BASE_URL`` for ``custom``."""
        if self.base_url is not None:
            return self.base_url
        values = env if env is not None else os.environ
        base_url = values.get("LLM_BASE_URL", "").strip()
        if not base_url:
            raise ValueError(
                "provider 'custom' requires LLM_BASE_URL to be set to an OpenAI-compatible endpoint"
            )
        return base_url


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "nvidia": ProviderPreset(
        slug="nvidia",
        base_url=NVIDIA_BASE_URL,
        key_env="NVIDIA_API_KEY",
        docs="https://build.nvidia.com/",
        notes=(
            "Free NVIDIA Developer Program; open-weight roster; limits unpublished "
            "(community ~40 RPM, no stated daily cap); prototyping/evaluation terms only."
        ),
    ),
    "gemini": ProviderPreset(
        slug="gemini",
        base_url=GEMINI_BASE_URL,
        key_env="GEMINI_API_KEY",
        docs="https://aistudio.google.com/rate-limit",
        notes=(
            "Google AI Studio free tier; limits are per-project and reset midnight Pacific; "
            "free-tier prompts may improve Google products, so public benchmark data only."
        ),
    ),
    "groq": ProviderPreset(
        slug="groq",
        base_url=GROQ_BASE_URL,
        key_env="GROQ_API_KEY",
        docs="https://console.groq.com/docs/rate-limits",
        notes="Fast open-weight models; read per-model RPM/RPD limits in the console.",
    ),
    "sambanova": ProviderPreset(
        slug="sambanova",
        base_url=SAMBANOVA_BASE_URL,
        key_env="SAMBANOVA_API_KEY",
        docs="https://cloud.sambanova.ai/",
        notes=(
            "Optional drip filler; do not link a card (it upgrades to the paid Developer tier)."
        ),
    ),
    "openrouter": ProviderPreset(
        slug="openrouter",
        base_url=OPENROUTER_BASE_URL,
        key_env="OPENROUTER_API_KEY",
        docs="https://openrouter.ai/docs/api_reference/limits",
        notes=(
            "Free ':free' models share a small daily request cap (50 RPD unless topped up); "
            "use for continuity with recorded fixtures."
        ),
    ),
    "cerebras": ProviderPreset(
        slug="cerebras",
        base_url=CEREBRAS_BASE_URL,
        key_env="CEREBRAS_API_KEY",
        docs="https://inference-docs.cerebras.ai/support/rate-limits",
        notes=(
            "Optional; confirm cardless access and a hard $0 cap before adding a key "
            "(reports conflict on whether a card is required)."
        ),
    ),
    "custom": ProviderPreset(
        slug="custom",
        base_url=None,
        key_env="OPENAI_API_KEY",
        docs="",
        notes="Any OpenAI-compatible endpoint configured via LLM_BASE_URL and OPENAI_API_KEY.",
    ),
}

# Providers that are retired or no longer free; kept here so docs and messages stay honest.
DROPPED_PROVIDERS: dict[str, str] = {
    "github": "GitHub Models was retired on 2026-07-30 (HTTP 410).",
    "mistral": "Mistral free mode no longer permits API calls (HTTP 402 code 2314).",
    "hf": "Hugging Face Inference Providers require purchased credits for free accounts.",
}


def resolve_preset(provider: str) -> ProviderPreset:
    """Look up a preset by slug, raising a readable error for unknown slugs."""
    slug = provider.strip().lower()
    preset = PROVIDER_PRESETS.get(slug)
    if preset is None:
        supported = ", ".join(PROVIDER_PRESETS)
        dropped = DROPPED_PROVIDERS.get(slug)
        detail = f" ({dropped})" if dropped else ""
        raise UnknownProviderError(
            f"unknown provider {provider!r}{detail}; expected one of: {supported}"
        )
    return preset


def missing_key_message(preset: ProviderPreset) -> str:
    """Readable guidance when a provider key is absent from the environment."""
    return (
        f"missing {preset.key_env} for provider {preset.slug!r}; "
        f"set it in the environment or .env (see {preset.docs or '.env.example'})"
    )


def format_presets() -> str:
    """Render the preset table for the runner's ``--list-presets`` flag."""
    lines: list[str] = []
    for preset in PROVIDER_PRESETS.values():
        base_url = preset.base_url or "$LLM_BASE_URL"
        lines.append(f"{preset.slug:<11} {base_url:<58} {preset.key_env:<20} {preset.notes}")
    if DROPPED_PROVIDERS:
        lines.append("")
        lines.append("Dropped / no longer free:")
        lines.extend(f"  {slug}: {reason}" for slug, reason in DROPPED_PROVIDERS.items())
    return "\n".join(lines)
