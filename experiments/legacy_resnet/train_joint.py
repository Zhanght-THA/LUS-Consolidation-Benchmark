"""Run the recovered three-class trainer for one explicitly selected ResNet model.

This is the historical 512 protocol, NOT the modern binary benchmark protocol.
See README.md before running. No training starts on import or --help.
"""
import argparse
import importlib.util
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('fpn_resnet34', 'deeplabv3plus_resnet34'))
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    data = args.data_root.resolve()
    output = args.output_dir.resolve()
    for folder in ('images_train', 'labels_train', 'images_validation', 'labels_validation'):
        if not (data / folder).is_dir():
            parser.error(f'Missing historical three-class data directory: {data / folder}')
    decoder = {'fpn_resnet34': 'FPN', 'deeplabv3plus_resnet34': 'DeepLabV3Plus'}[args.model]
    checkpoint = output / 'ablation_weights' / f'{decoder}_resnet34_best.pth'
    if checkpoint.exists():
        parser.error(f'Refusing to overwrite existing checkpoint: {checkpoint}')
    source = Path(__file__).resolve().parent / 'historical' / 'ablation.py'
    output.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    try:
        # The archived module creates ./ablation_weights on import.
        os.chdir(output)
        spec = importlib.util.spec_from_file_location('historical_joint_resnet', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.Config.DATA_DIR = str(data)
        for split, suffix in (('TRAIN', 'train'), ('VAL', 'validation'), ('TEST', 'test')):
            setattr(module.Config, f'{split}_IMG_DIR', str(data / f'images_{suffix}'))
            setattr(module.Config, f'{split}_MASK_DIR', str(data / f'labels_{suffix}'))
        module.train_and_validate(decoder, 'resnet34', str(checkpoint))
    finally:
        os.chdir(old_cwd)


if __name__ == '__main__':
    main()
