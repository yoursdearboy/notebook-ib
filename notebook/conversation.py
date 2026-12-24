"""Turns of the active chat and what the latest request refers to."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["Turn"]


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    text: str
