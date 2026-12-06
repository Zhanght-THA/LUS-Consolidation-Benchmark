# Evaluation

Activate the environment for your model and run the following commands from the repository root. List the available full-split evaluators:

```bash
python tools/evaluate.py --list
```

Options after `--` are forwarded to the selected backend. A SegFormer example:

```bash
python tools/evaluate.py --model segformer_b2 --size 512 -- \
  --checkpoint /path/to/best.pt --size 512 \
  --base-model ./configs/segformer-b2 --local-files-only \
  --data-root /path/to/Size_512 \
  --output-dir ./outputs/evaluation/segformer_512 \
  --splits test --labels 1
```

For the native YOLO26s semantic evaluator:

```bash
python evaluation/native/evaluate_yolo26s_sem.py \
  --checkpoint /path/to/best.pt --size 224 \
  --data-root /path/to/Size_224 \
  --output-dir ./outputs/evaluation/yolo26s_224 \
  --splits test --labels 1
```

Use the checkpoint and test data from the same track. For SegFormer-B2 at 224, change both size arguments to 224 and supply the corresponding checkpoint, dataset root and output directory.

To see the arguments for another model, replace the model identifier and size in the following command:

```bash
python tools/evaluate.py --model segformer_b2 --size 512 -- --help
```

A dash in the evaluator list indicates that the model uses its training backend for full-split evaluation. For SAM3, select the evaluator that matches the checkpoint format as described in the [SAM3 guide](../experiments/foundation/sam3/README.md).
