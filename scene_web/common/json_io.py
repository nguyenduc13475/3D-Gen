"""JSON serialization for numerical data."""

import json
from pathlib import Path

import numpy as np


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]

    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())

    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    return value


def save_json(path, value):
    Path(path).write_text(
        json.dumps(
            finite_json(value),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
