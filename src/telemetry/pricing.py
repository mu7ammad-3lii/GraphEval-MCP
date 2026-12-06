"""Token pricing used to annotate LLM spans with an estimated USD cost."""

from __future__ import annotations

# USD per 1M tokens: (prompt, completion).
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4o": (2.50, 10.00),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
    "google/gemini-2.0-flash-001": (0.10, 0.40),
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
}

_PER_TOKEN = 1_000_000.0


def price_for(model: str) -> tuple[float, float] | None:
    """Resolve a price pair, accepting model ids with or without a provider prefix."""
    if model in MODEL_PRICES:
        return MODEL_PRICES[model]
    if "/" in model:
        bare = model.split("/", 1)[1]
        if bare in MODEL_PRICES:
            return MODEL_PRICES[bare]
    if model.endswith(":free"):
        return (0.0, 0.0)
    return None


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate cost in USD; unknown models are reported as zero."""
    prices = price_for(model)
    if prices is None:
        return 0.0
    prompt_price, completion_price = prices
    prompt_cost = (max(prompt_tokens, 0) / _PER_TOKEN) * prompt_price
    completion_cost = (max(completion_tokens, 0) / _PER_TOKEN) * completion_price
    return round(prompt_cost + completion_cost, 8)
