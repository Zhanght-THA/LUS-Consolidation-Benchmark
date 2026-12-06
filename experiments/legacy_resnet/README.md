# Recovered ResNet34 training entries

FPN-ResNet34 and DeepLabV3+-ResNet34 are **CNNs**. "Legacy transfer" describes
checkpoint provenance / evaluation usage, not an architecture family.

## What was recovered

On 2026-12-05, the original workstation's VS Code local history yielded:

* `historical/ablation.py`: the latest recovered `ML/ablation.py` snapshot;
* `historical/ablation_earlier.py`, `ablation_old.py`, `ablation_main.py`: other
  recovered versions, retained separately rather than silently merged;
* `historical/train_legacy_resnet_transfer_224.py`: a separate later 224
  consolidation fine-tuning entry, initialized from the joint checkpoints.

Files in `historical/` preserve the recovered training logic. The 224 snapshot
has workstation paths redacted; its original and released hashes are both recorded. Snapshot identifiers,
editor timestamps and SHA-256 hashes are in `historical/provenance.json`.
Editor timestamps are not training timestamps. These sources establish the
available training code, **not which exact snapshot produced a particular
checkpoint**. Original execution logs and checkpoint identity remain unverified.
No weights, images or patient records are included.

The registry now points to the newly requested [binary training protocol](BINARY_PROTOCOL.md).
Historical evaluation remains available directly through `evaluation/legacy_resnet.py`.
These recovered sources and historical results are not evidence for the new binary runs.

## Original joint training (latest recovered ablation.py)

| Setting | Recovered implementation |
|---|---|
| Encoder | ResNet34, ImageNet initialization via segmentation_models_pytorch |
| Decoder | FPN or DeepLabV3Plus |
| Input/output | RGB, resized 512 x 512; three logits (background / B-line / consolidation) |
| Optimizer | AdamW, LR 1e-4, weight decay 1e-4 |
| Batch / workers | 8 / 4, train shuffle |
| Duration | 50 epochs; no scheduler, warmup or early stopping |
| Loss | CrossEntropy + multiclass DiceLoss (unweighted sum) |
| Normalization | ImageNet mean/std |
| Augmentation | Horizontal flip .5, elastic transform .3, Gaussian noise .3, brightness/contrast .2 |
| Additional preprocessing | Fixed image erasure regions and dynamic bright-text erasure; inspect source before reuse |
| Best selection | Average of batch Dice values; each batch averages foreground classes 1 and 2; empty/empty class = 1 |
| Seed / precision | No explicit seed; no AMP context |
| Checkpoint | Model state_dict only, named FPN_resnet34_best.pth or DeepLabV3Plus_resnet34_best.pth |

This validation score is **not** the current per-image binary consolidation
mean Dice. Do not label the historical training as the common 600-epoch protocol.
The original dataset uses `images_train`, `labels_train`, `images_validation`,
`labels_validation`, `images_test`, `labels_test`, and masks with class IDs 0/1/2.
The fixed erasure coordinates assume the original image geometry. Binary masks
cannot be substituted for these three-class labels without changing the task.
The archived mask remapping (`mask > NUM_CLASSES` to 1) is retained as evidence;
it is not a general-purpose label conversion rule.

Run only a selected model with the thin wrapper (same training function/defaults,
explicit paths, no automatic test evaluation or 16-model sweep):

```bash
python experiments/legacy_resnet/train_joint.py \
  --model fpn_resnet34 --data-root /path/to/original_three_class_dataset \
  --output-dir ./outputs/historical_fpn
```

The original `ablation.py` main sweeps 16 encoder/decoder combinations and skips
existing checkpoint files. The wrapper intentionally avoids that orchestration.

## Separate 224 fine-tuning entry

`train_transfer_224.py` is a portable copy of the recovered 224 source: only the
evaluator lookup, default filesystem paths and introductory documentation change.
It reuses `evaluation/legacy_resnet.py`. The optimization/selection code is intact.

Defaults: AdamW LR 1e-5, weight decay 1e-4, batch 16, 600 epochs, warmup 10,
cosine minimum LR 1e-7, patience 15, seed 42, BF16, gradient clip 1.0;
weighted CE (foreground weight 5) x .4 + consolidation soft Dice x .6;
train horizontal flip .5, ImageNet normalization, strict checkpoint initialization.
Its three-class `auto` output decoding resolves to **softmax argmax**, despite
the original prose describing a fixed threshold. Its validation excludes empty
GT images. This behavior has not been silently changed.

```bash
python experiments/legacy_resnet/train_transfer_224.py \
  --models fpn_resnet34 --weights-root /path/to/joint_checkpoints \
  --data-root /path/to/historical_Size_224_filtered \
  --output-root ./outputs/legacy_resnet/finetune_224
```

Historical hard count checks are 27008/2813/3660, different from the current
published dataset. Do not bypass this silently: `--skip-count-check` exists in
the original script but using different data defines a different run. Its resume
checkpoint lacks full RNG restoration; do not claim exact deterministic resume.

Dependencies include PyTorch, NumPy, OpenCV, albumentations, SMP, tqdm, SciPy and
Matplotlib. Exact original training package versions were not recovered; an
evaluation environment version is not proof of the original training environment.

## Verification scope

Source hashes, Python syntax, portable-copy function equivalence, evaluator API
references and registry consistency were checked. Recovery does not rerun GPU
training or validate numerical reproduction of historical checkpoints.
