#!/usr/bin/env python3
"""Compatibility adapter for reviewed scripts that still use module globals."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--kind",
        choices=("april_general", "april_general224", "april_additional512", "mamba512"),
        required=True,
    )
    p.add_argument("--script", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--size", type=int, choices=(224, 512), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-mode", choices=("formal",), required=True)
    p.add_argument("--april-root", type=Path, required=True)
    args = p.parse_args()

    sys.path.insert(0, str(args.april_root.resolve()))
    spec = importlib.util.spec_from_file_location("_lusbench_configured_entry", args.script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {args.script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(args.script.resolve().parent))
    spec.loader.exec_module(module)
    module.MODELS_TO_RUN = [args.model]
    module.RUN_MODE = args.run_mode
    module.OUTPUT_ROOT = args.output_dir.resolve()
    module.PROJECT_ROOT = args.april_root.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lusbench.registry import find_route
    from lusbench.training_config import read_models, track_options
    row = read_models()[find_route(args.model, args.size).display_name]
    track = track_options(row, args.size)
    settings = dict(batch_size=int(track["physical batch size"]),
                    grad_accum=int(track["accumulation steps"]),
                    lr=float(track["initial learning rate"]),
                    grad_clip_norm=float(track["gradient clipping"]),
                    amp_dtype=track["training precision"])
    spec = module.MODEL_SPECS[args.model]
    spec.update(settings)
    if "override_by_size" in spec:
        spec["override_by_size"].setdefault(args.size, {}).update(settings)
    if args.kind in {"april_general", "april_general224"}:
        # These trainers rebuild OUTPUT_ROOT from OUTPUT_BASE for each task.
        module.OUTPUT_BASE = args.output_dir.resolve()
        module.RUN_SIZES = [args.size]
        module.DATA_ROOTS = {args.size: args.data_root.resolve()}
    elif args.kind == "april_additional512":
        if args.size != 512:
            raise ValueError("april_additional512 accepts only Size_512")
        module.DATA_ROOT = args.data_root.resolve()
    else:
        if args.size != 512:
            raise ValueError("mamba512 adapter accepts only Size_512")
        module.DATA_ROOT = args.data_root.resolve()
    module.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
