"""Binary ResNet benchmark: reuse the U-Net protocol, replace architecture only.

Use tools/train.py. Historical three-class weights are not initialization inputs.
"""
from pathlib import Path
import argparse
import copy
import importlib.util
import sys

MODELS = ('fpn_resnet34', 'deeplabv3plus_resnet34')


def load_backend(size):
    path = Path(__file__).resolve().parents[1] / 'monai' / (
        'train_512.py' if size == 512 else 'train_224_filtered.py')
    spec = importlib.util.spec_from_file_location(f'_resnet_binary_protocol_{size}', path)
    backend = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backend
    spec.loader.exec_module(backend)
    return backend


def model_class(model_name):
    import torch.nn as nn

    class BinaryResNet(nn.Module):
        def __init__(self, in_channels=3, num_classes=2, pretrained=False, **kwargs):
            super().__init__()
            if pretrained or num_classes != 2:
                raise ValueError('This route requires random initialization and two output logits')
            import segmentation_models_pytorch as smp
            constructor = getattr(smp, 'FPN' if model_name == 'fpn_resnet34' else 'DeepLabV3Plus', None)
            if constructor is None:
                # Some installed SMP packages only expose decoder submodules.
                if model_name == 'fpn_resnet34':
                    from segmentation_models_pytorch.decoders.fpn.model import FPN as constructor
                else:
                    from segmentation_models_pytorch.decoders.deeplabv3.model import DeepLabV3Plus as constructor
            self.network = constructor(encoder_name='resnet34', encoder_weights=None,
                                       in_channels=1, classes=2, activation=None)

        def forward(self, image):
            # Shared loaders replicate grayscale; restore native 1-channel input,
            # exactly as the U-Net wrapper does. No learned input adapter.
            if image.shape[1] == 3:
                image = image.mean(dim=1, keepdim=True)
            elif image.shape[1] != 1:
                raise ValueError('Expected grayscale or replicated grayscale')
            return self.network(image)

    return BinaryResNet


def configure_backend(backend, size):
    baseline = copy.deepcopy(backend.MODEL_SPECS['monai_unet'])
    backend.MODEL_SPECS = {}
    for name in MODELS:
        spec = copy.deepcopy(baseline)
        spec['batch_size'] = 4
        spec['grad_accum'] = 1
        spec['architecture'] = 'binary_scratch_' + name
        spec['arch_params'] = {'native_input_channels': 1,
                              'initialization': 'random', 'output_classes': 2,
                              'pool_norm': 'original_bn', 'tail_batch_policy': 'last5_as_3_plus_2'}
        if size == 224:
            spec['family'] = 'cnn'
        backend.MODEL_SPECS[name] = spec
    if size == 512:
        backend.MODEL_NAMES = MODELS

        def register(_=None):
            from medseg.models import networks
            for name in MODELS:
                key = 'binary_scratch_' + name
                if key not in networks._SPECIAL_ARCHS:
                    networks._SPECIAL_ARCHS[key] = model_class(name)

        backend.register_monai_architectures = register
    else:
        backend.ALL_MODELS = MODELS
        backend.MONAI_MODELS = MODELS  # parser default group only; metadata says CNN
        backend.MAMBA_MODELS = ()
        backend.build_model = lambda name, *args, **kwargs: model_class(name)()



def install_full_traversal_batching(backend, size):
    from torch.utils.data import DataLoader, RandomSampler, BatchSampler
    class NoSingletonBatchSampler(BatchSampler):
        def __iter__(self):
            pending = None
            for batch in super().__iter__():
                if pending is not None:
                    if len(batch) == 1:
                        combined = pending + batch
                        yield combined[:3]
                        yield combined[3:]
                        pending = None
                        continue
                    yield pending
                pending = batch
            if pending is not None:
                yield pending
    def loader(dataset, *args, **kwargs):
        if kwargs.get('shuffle', False) and kwargs.get('batch_size') == 4:
            kwargs.pop('shuffle')
            kwargs.pop('batch_size')
            kwargs.pop('drop_last', None)
            sampler = RandomSampler(dataset, generator=kwargs.get('generator'))
            kwargs['batch_sampler'] = NoSingletonBatchSampler(sampler, 4, False)
        return DataLoader(dataset, *args, **kwargs)
    target = backend.PROTOCOL if size == 512 else backend
    target.DataLoader = loader


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--size', type=int, choices=(224, 512), required=True)
    args, remaining = parser.parse_known_args()
    backend = load_backend(args.size)
    configure_backend(backend, args.size)
    install_full_traversal_batching(backend, args.size)
    if args.size == 512:
        # This new experiment must use every selected sample; reject attempts to
        # re-enable the legacy area threshold rather than silently filtering.
        for i, value in enumerate(remaining):
            if value.startswith('--min-foreground-pixels=') and value.split('=', 1)[1] != '0':
                parser.error('Dataset is fixed: min-foreground-pixels must be 0')
            if value == '--min-foreground-pixels' and remaining[i+1] != '0':
                parser.error('Dataset is fixed: min-foreground-pixels must be 0')
        remaining += ['--min-foreground-pixels', '0']
    sys.argv = [sys.argv[0], *remaining]
    backend.main()


if __name__ == '__main__':
    main()
