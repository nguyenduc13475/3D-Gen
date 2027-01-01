"""Runtime feature flags shared by web runs and benchmark runs."""

import os

_FALSE = {"0", "false", "off", "no", ""}


def _enabled(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in _FALSE


def benchmark_enabled() -> bool:
    """True when running the stripped benchmark/export path."""
    return _enabled("SCENE_BENCHMARK", "0")


def watch_enabled() -> bool:
    return _enabled("SCENE_WATCH", "1")
