"""Shared token masking for explainers and the masking evaluation."""


def mask_text(tokens: list[str], hidden_positions, mask_token: str) -> str:
    hidden = set(hidden_positions)
    return " ".join(
        mask_token if position in hidden else token
        for position, token in enumerate(tokens)
    )
