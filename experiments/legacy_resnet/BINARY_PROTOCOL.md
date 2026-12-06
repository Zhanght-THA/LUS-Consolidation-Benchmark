# New binary CNN training protocol

This is a new experiment, not a relabeling of historical three-class weights.
Both FPN-ResNet34 and DeepLabV3+-ResNet34 use SMP with `encoder_weights=None`,
one native grayscale input channel and two output logits (background/consolidation).
No historical weights or ImageNet initialization are loaded.

Original BatchNorm is retained, including DeepLab ASPPPooling. Physical batch
4 and accumulation 1 are used. A singleton training tail is redistributed as
3+2 from the last five samples, without dropping or duplicating any sample.

The entry `train_binary_scratch.py` selects the existing U-Net backend for each
track, copies its model runtime specification, and replaces only the model factory.
Thus loss, preprocessing, augmentation, optimizer, scheduling, checkpoint selection,
and final validation-best test evaluation use the same code as U-Net.

Defaults: batch 4 x accumulation 1; AdamW LR/weight decay 1e-4; BF16;
gradient clip .5; 600 epochs, warmup 10, patience 15, random seed per run;
0.4 weighted CE (foreground weight 5) + 0.6 Dice;
fixed threshold .5, per-image validation mean Dice, min improvement 1e-4;
full traversal with shuffle, no balancing; fixed /255 scaling without per-image
min-max or additional mean/std normalization. Augmentation is inherited unchanged.

**Fixed dataset membership:** both tracks retain every image/mask pair in the
selected train/val/test directories. No foreground-area threshold is applied.
224 uses the already selected positive-patch dataset; unexpected empty GTs are
reported and retained, not silently dropped. Shape/pairing errors stop the run.
Train shuffles without replacement; validation/test do not shuffle.

```bash
python tools/train.py --model fpn_resnet34 --size 512 \
  --data-root /path/to/Audit_data/Size_512 --output-dir ./outputs/new_binary
python tools/train.py --model deeplabv3plus_resnet34 --size 224 \
  --data-root /path/to/Audit_data/Size_224 --output-dir ./outputs/new_binary
```

Either model supports either size. Use `--dry-run` to inspect commands or
`--run-mode smoke` for a short run before formal training. Output paths include
`binary_bn_batch4_v2/<size>/<model>` to separate them from historical runs.
Use the CNN/MONAI environment plus `segmentation-models-pytorch` (the historical
evaluation used SMP 0.5.0; a new run must record its actual version).
The 512 backend requires the bundled APRIL tree and MONAI, even for this factory.

The training backend performs the final best-checkpoint test. Do not send new
two-logit checkpoints to the historical channel-2 evaluator or historical smoke
adapter. No separate checkpoint-only evaluator is registered for the new route.

Local validation covered routing, syntax, inherited configuration and model
wrapper contracts. Real backend/GPU smoke and dataset audit are performed on
the original host before formal training. See that run's status and logs for
completion evidence; source availability alone is not a completed experiment.
