"""USD per million tokens (input, output). Claude API first-party list prices."""
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, (4.00, 20.00))  # unknown model: price conservatively
    return (input_tokens * pin + output_tokens * pout) / 1_000_000
