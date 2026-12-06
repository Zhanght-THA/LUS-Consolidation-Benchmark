import importlib.util
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
class NativeImportTests(unittest.TestCase):
    def test_numeric_metrics_import_without_matplotlib(self):
        import numpy as np
        for relative in ('evaluation/native/segmentation_eval_common.py',
                         'experiments/yolo26s/segmentation_eval_common.py'):
            with self.subTest(relative=relative), patch.dict(sys.modules,
                    {'matplotlib': None, 'matplotlib.pyplot': None, 'cv2': types.ModuleType('cv2')}):
                spec = importlib.util.spec_from_file_location('metric_fixture', ROOT / relative)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                gt = np.zeros((224, 224), dtype=bool)
                gt[10, 10] = True
                self.assertEqual(module._hd_hd95(np.zeros_like(gt), gt), (224.0, 224.0))

    def test_native_loader_resolves_sibling_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'local_fixture.py').write_text('VALUE = 42\n')
            script = root / 'entry.py'
            script.write_text('from local_fixture import VALUE\ndef main():\n    assert VALUE == 42\n    assert EPOCHS == 600\n')
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/_run_native_training.py'),
                '--kind', 'yolo26s', '--script', str(script), '--size', '512',
                '--data-root', str(root), '--output-dir', str(root), '--run-mode', 'formal'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

if __name__ == '__main__':
    unittest.main()
