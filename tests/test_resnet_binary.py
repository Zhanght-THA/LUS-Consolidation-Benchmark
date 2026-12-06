import copy
import importlib.util
from pathlib import Path
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('binary_resnet', ROOT / 'experiments/legacy_resnet/train_binary_scratch.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class ResNetBinaryTests(unittest.TestCase):
    def test_protocol_model_swap_preserves_baseline_runtime(self):
        for size in (224, 512):
            baseline = {'architecture': 'unet', 'arch_params': {'channels': [32]},
                        'batch_size': 1, 'grad_accum': 4, 'lr': 1e-4,
                        'grad_clip_norm': .5, 'amp_dtype': 'bf16'}
            backend = types.SimpleNamespace(MODEL_SPECS={'monai_unet': copy.deepcopy(baseline)})
            entry.configure_backend(backend, size)
            for value in backend.MODEL_SPECS.values():
                self.assertEqual(value['batch_size'], 4)
                self.assertEqual(value['grad_accum'], 1)
                for key in ('lr', 'grad_clip_norm', 'amp_dtype'):
                    self.assertEqual(value[key], baseline[key])

    def test_random_binary_constructor_and_gray_forward(self):
        import torch
        calls = []
        def constructor(**kwargs):
            calls.append(kwargs)
            return torch.nn.Conv2d(1, 2, 1)
        fake_smp = types.SimpleNamespace(FPN=constructor, DeepLabV3Plus=constructor)
        with patch.dict('sys.modules', {'segmentation_models_pytorch': fake_smp}):
            for name in entry.MODELS:
                model = entry.model_class(name)()
                gray = torch.rand(1, 1, 32, 32)
                output = model(gray.repeat(1, 3, 1, 1))
                self.assertEqual(tuple(output.shape), (1, 2, 32, 32))
                torch.testing.assert_close(output, model(gray))
                output.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertIsNone(calls[-1]['encoder_weights'])
                self.assertEqual(calls[-1]['in_channels'], 1)
                self.assertEqual(calls[-1]['classes'], 2)
                with self.assertRaises(ValueError):
                    entry.model_class(name)(pretrained=True)


if __name__ == '__main__':
    unittest.main()
