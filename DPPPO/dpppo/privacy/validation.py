from __future__ import annotations


def validate_private_ppo(privacy_enabled: bool, ppo_epochs: int) -> None:
    if ppo_epochs <= 0:
        raise ValueError("ppo_epochs must be positive")
    if privacy_enabled and ppo_epochs != 1:
        raise ValueError(
            "DPPPO requires ppo_epochs=1 when privacy is enabled, matching the paper's privacy analysis."
        )

