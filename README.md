# LUS Consolidation Segmentation Benchmark

Training and evaluation code for pulmonary-consolidation segmentation in lung ultrasound images. The benchmark includes 36 models on 512 x 512 images and 224 x 224 patches, covering CNN, Transformer, Mamba, RWKV, foundation-model, YOLO and other architectures.

## Installation

The benchmark experiments used Linux and an NVIDIA GPU. Install only the profile for your model. The commands below use a Linux shell (native Linux or Ubuntu under WSL2), Conda and Git. Profiles that compile CUDA operators also require the matching CUDA toolkit and a C++ compiler.

```bash
git clone https://github.com/Zhanght-THA/LUS-Consolidation-Benchmark.git
cd LUS-Consolidation-Benchmark
python tools/install_profile.py base
conda activate "$PWD/.venvs/base"
```

Replace `base` in both commands with the profile for your model. Add `--plan` to the installer command to preview all installation steps.

| Profile | Models | Python | PyTorch |
|---|---|---|---|
| base | General CNN and Transformer models, SegFormer, YOLO, S2DENet, SAM2, MedSAM and SAMUS | 3.10.20 | 2.5.1+cu124 |
| ssm | Mamba and RWKV | 3.11.15 | 2.5.1+cu121 |
| usfm | USFM | 3.9.25 | 2.4.1+cu118 |
| sam3 | SAM3 | 3.12.13 | 2.10.0+cu128 |

The installer reads the Python and package versions, external source revisions and build steps from [software_environments.json](configs/software_environments.json).

When running MedSAM or SAMUS from the checkout root, pass `--medsam-source-dir .external/medsam` or `--samus-source-dir .external/samus` respectively.

## Dataset

Images are extracted from patient videos. Training, validation and test patients are disjoint within each track.

| Track | Training images | Validation images | Test images | Total |
|---:|---:|---:|---:|---:|
| 512 | 16,131 | 2,111 | 1,539 | 19,781 |
| 224 | 26,017 | 2,796 | 3,557 | 32,370 |

Each track contains 91 training, 12 validation and 11 test patients. Two physicians annotate independently. If their Dice exceeds 0.95, the union of their masks is used; otherwise a third physician supplies the reference mask.

Dataset is available at https://doi.org/10.5281/zenodo.24386012 soon once the paper is accepted.

## Training

[Model_Configuration.csv](configs/Model_Configuration.csv) lists initialization, trainable parameters, batch sizes, precision, preprocessing and training settings for both tracks. The [supplementary material](Supplement/) also includes lesion detection, AP and FROC results at three mask IoU thresholds.

Activate the model's environment and run the commands from the repository root. Use `python tools/train.py --list` to find model identifiers and supported image sizes.

To train SegFormer-B2 on the 512 track, set `--data-root` to the dataset directory and `--base-model` to your local SegFormer-B2 initialization directory.

```bash
python tools/train.py --model segformer_b2 --size 512 \
  --data-root /path/to/Size_512 --output-dir ./outputs/training -- \
  --base-model /path/to/segformer-b2
```

For the 224 track, use `--size 224` and `--data-root /path/to/Size_224`.

## Evaluation

To evaluate the trained model on the 512 test split, set `--checkpoint` to the `best_segformer_b2_512.pt` file saved during training.

```bash
python tools/evaluate.py --model segformer_b2 --size 512 -- \
  --checkpoint /path/to/best_segformer_b2_512.pt --size 512 \
  --base-model ./configs/segformer-b2 --local-files-only \
  --data-root /path/to/Size_512 --splits test --labels 1 \
  --output-dir ./outputs/evaluation/segformer_512
```

See the [evaluation guide](evaluation/README.md) for full-test evaluation commands for other models.

## Weights

Weights are distributed separately from this code repository. Place checkpoints under `Pth/<family>/<224,512>/<model>/`, preserving the model folder names and checkpoint filenames. The evaluation guide describes how to supply this root.

## License

Except for separately licensed third-party material, repository-authored code and documentation are provided under the [PolyForm Noncommercial License 1.0.0](LICENSE).

Third-party code retains its own licenses; this license does not replace or restrict rights granted by those licensors. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights and datasets are licensed separately under their accompanying terms.
