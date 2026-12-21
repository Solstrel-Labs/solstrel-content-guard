"""Solstrel Content Guard — fast, local CPU multilingual content moderation (zero PyTorch)."""

from .guard import (
    CATEGORIES,
    DEFAULT_CATEGORY_THRESHOLDS,
    LABELS,
    TIER_REPOS,
    ContentGuard,
    ModerationResult,
)

__version__ = "1.0.0"
__all__ = [
    "CATEGORIES",
    "DEFAULT_CATEGORY_THRESHOLDS",
    "LABELS",
    "TIER_REPOS",
    "ContentGuard",
    "ModerationResult",
    "__version__",
]
