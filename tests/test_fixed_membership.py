"""Exercise actual loader code with empty, tiny, edge and ordinary masks.

Extract only dataset definitions so these CPU tests need no external model repos.
"""
import ast
from pathlib import Path
import tempfile
import types
import unittest
from typing import Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(nodes) == len(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace


class FixedMembershipTests(unittest.TestCase):
    def test_small_empty_edge_masks_are_all_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'images').mkdir(); (root/'masks').mkdir()
            for index, count in enumerate((0, 1, 99, 120)):
                a = np.zeros((224, 224), dtype=np.uint8)
                a.flat[:count] = 1
                Image.fromarray(a).save(root/'masks'/f'{index}.png')
                Image.fromarray(a).save(root/'images'/f'{index}.png')
            common = dict(Dataset=Dataset, Path=Path, np=np, torch=torch, Image=Image, Any=Any,
                          tqdm=lambda x, **kw: x)
            ns = definitions('experiments/rwkv/train_512.py', {'ConsolidationDataset', 'normalize_mask_key'}, dict(common))
            ds = ns['ConsolidationDataset'](root, augment=False, min_foreground_pixels=0, max_samples=None)
            self.assertEqual(len(ds), 4)
            with self.assertRaises(ValueError):
                ns['ConsolidationDataset'](root, augment=False, min_foreground_pixels=100, max_samples=None)
            for name in ('samus', 'sam2', 'medsam'):
                ns = dict(common,
                    resolve_pairs=lambda r: [(p, r/'masks'/p.name) for p in sorted((r/'images').glob('*.png'))],
                    load_binary_mask=lambda p, values: torch.from_numpy(np.array(Image.open(p)) > 0))
                definitions(f'experiments/foundation/train_{name}_512.py', {'ConsolidationDataset'}, ns)
                ds = ns['ConsolidationDataset'](root, [1], 0, 224, False)
                self.assertEqual(len(ds), 4)
                self.assertEqual(ds.excluded_pairs, 0)
            for rel, function in [('experiments/segformer/train_224_filtered.py', 'scan_split'),
                                  ('experiments/yolo26s/train_224_filtered.py', 'scan_filtered_split')]:
                ns = dict(common, DATA_ROOT=root.parent, IMAGE_SIZE=224, IMAGE_EXTENSIONS={'.png'},
                          MAX_SAMPLES_PER_SPLIT=None, MASK_LABEL_VALUES=[1], log=lambda *a: None,
                          find_mask=lambda folder, p: folder/p.name,
                          read_gray=lambda p: np.array(Image.open(p)),
                          read_mask=lambda p: np.array(Image.open(p)) > 0,
                          read_binary_mask=lambda p, values: np.array(Image.open(p)) > 0)
                definitions(rel, {function}, ns)
                self.assertEqual(len(ns[function](root.name)), 4)

    def test_bn_tail_covers_each_index_once(self):
        ns = definitions('experiments/legacy_resnet/train_binary_scratch.py', {'install_full_traversal_batching'}, {})
        backend = types.SimpleNamespace()
        ns['install_full_traversal_batching'](backend, 224)
        for n in (9, 16131, 26017):
            batches = list(backend.DataLoader(torch.arange(n), batch_size=4, shuffle=True, drop_last=False))
            torch.testing.assert_close(torch.cat(batches).sort().values, torch.arange(n))
            self.assertGreaterEqual(min(map(len, batches)), 2)
            self.assertLessEqual(max(map(len, batches)), 4)


if __name__ == '__main__':
    unittest.main()
