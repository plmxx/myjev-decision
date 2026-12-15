"""Result types shared by every backend. Kept free of mlx/torch imports so the NVIDIA path
never pulls in Apple-silicon dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    """The answer to one typed question."""

    choice: str
    probabilities: dict[str, float]
