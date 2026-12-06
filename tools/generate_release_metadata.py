#!/usr/bin/env python3
"""Validate the published training configuration against registered routes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lusbench.registry import ROUTES  # noqa: E402


from lusbench.training_config import read_models, track_options


def main() -> int:
    models = read_models()
    if set(models) != {route.display_name for route in ROUTES}:
        raise ValueError("Model coverage differs from the registered training routes")
    for route in ROUTES:
        track = track_options(models[route.display_name], route.size)
        if int(track["physical batch size"]) < 1 or float(track["initial learning rate"]) <= 0:
            raise ValueError(f"Invalid training settings for {route.display_name}, {route.size}")
    print(f"Validated {len(models)} models and {len(ROUTES)} track configurations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
