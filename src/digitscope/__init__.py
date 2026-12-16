"""DigitScope: Browser-native CNN interpretability & domain-shift lab."""

from __future__ import annotations

__all__ = [
    "BaselineCNN",
    "GlassBoxWrapper",
    "HardenedCNN",
    "MahalanobisOOD",
    "ParametricUMAPHead",
    "TemperatureScaler",
    "compute_ece",
    "load_baseline_model",
]


def __getattr__(name: str):
    if name in __all__:
        from digitscope import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
