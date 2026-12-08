# Reproducibility Guide

There are three separate goals:

1. **Evaluate frozen weights:** load the previously trained checkpoint and run inference without changing model parameters. This checks the reported test result and does not require training.
2. **Reproduce training:** use the recorded full training configuration and select a checkpoint on validation. New weights and exact scores can differ.
3. **Smoke-test training:** run one epoch with only two training batches into a separate output directory. This checks the mechanics but does not reproduce the reported model or score.

All commands below run from the repository root. The prepared data and checkpoints must be obtained separately. The original test set was previously audited; see the [data card](DATA_CARD.md) and [model card](MODEL_CARD.md).

## Data and environment

Use Python 3.12 and prepare the following directories:

```text
DATA_ROOT/
  train/images/*.png
  train/masks/*.png
  val/images/*.png
  val/masks/*.png
  test/images/*.png
  test/masks/*.png
```

The [prepared dataset](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv) has 4,200 / 400 / 400 image-mask pairs before policy selection. Use the exact data files and the repository manifest. Access to Drive links and upstream terms should be checked by the reader. Set paths to locations on the reader's machine:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
python -m pytest tests -q
export DATA_ROOT=/path/to/cubicasa5k_512_v2
export UNET_CHECKPOINT=/path/to/UNet_D_best.pt
export OUTPUT_ROOT=/path/to/a/new/output/directory
```

`requirements-repro.txt` specifies the direct package versions used in the local U-Net CPU check, not a complete lock of transitive dependencies. On a CUDA machine, install a compatible PyTorch build and record its version. The actual dataset, checkpoints, and ImageNet initialization may need separate network access.

## U-Net D: evaluate without training

Obtain the [U-Net D checkpoint](https://drive.google.com/file/d/1RCMaxzOzYsX6Hu6y0ROWBoZG17LYUV2i/view) or the original team copy. The local reproduction used the checkpoint whose MD5 is `a306586ed4e63239ab0ea733e7ba9709`.

```bash
python -m unet.evaluate \
  --checkpoint "$UNET_CHECKPOINT" \
  --data-root "$DATA_ROOT" \
  --split test_original_400 \
  --out "$OUTPUT_ROOT/unet_original_test.json"
```

The primary result is `test_original_400.miou4`; the saved team result is approximately 0.7903. The command reads the checkpoint and data and writes evaluation JSON; it does not train or overwrite the checkpoint. Omit `--split` to additionally evaluate the audited validation and test subsets.

On 2026-12-08, the team separately evaluated the same checkpoint and prepared original 400 test images on macOS arm64 CPU with Python 3.12.10, PyTorch 2.10.0, torchvision 0.25.0, segmentation-models-pytorch 0.3.3, NumPy 2.2.6, and Pillow 11.3.0. The foreground mIoU was 0.79032094, matching the recorded 0.790321 to six decimals. The previous code and environment did not have an immutable transitive lock; this check does not guarantee bitwise-identical predictions across platforms.

The same frozen-checkpoint evaluation was also run in Colab on a T4, yielding 0.7903 on all 400 test plans. The [saved validation record](../results/reproduction/README.md) includes the environment, result JSON, and scope. This was a staged code/data run, not an end-to-end execution of the clean notebook.

## U-Net D: full training

```bash
python -m unet.train \
  --config unet/configs/exp_D.json \
  --data-root "$DATA_ROOT" \
  --out-root "$OUTPUT_ROOT"
```

The config uses the audited train/validation policy, no augmentation, CE plus Dice, and a maximum of 24 epochs. Training creates a run-name subdirectory with `config.json`, `history.json`, `last.pt`, and validation-selected `best.pt`. The trainer resumes if `last.pt` already exists: choose a new output directory to start from scratch. ImageNet encoder initialization may be downloaded on the first run.

To evaluate a newly trained model, set `UNET_CHECKPOINT` to its saved `best.pt` and run the evaluation command above. The original run did not fix a seed, whereas the current module defaults to seed 42; an exact numerical match after retraining is not expected.

## U-Net D: short training smoke test

```bash
python -m unet.train \
  --config unet/configs/exp_D_smoke.json \
  --data-root "$DATA_ROOT" \
  --out-root "$OUTPUT_ROOT"
```

This separate config runs a maximum of one epoch, batch size two, and two training batches, followed by the normal audited validation pass. It writes to a distinct run-name subdirectory and updates model weights. Use a fresh output root to avoid resuming an old smoke run. Its weights and scores are not the 24-epoch result.

In Colab, the training loop was checked with two real-data batches and two validation plans, initialized from the D checkpoint, and wrote new checkpoints successfully. That abbreviated check did not exercise the full validation set or the initial ImageNet weight download.

## SAM3 LoRA: evaluation and full training

The [clean SAM3 notebook](../notebooks/PlanSeg_SAM3_clean.ipynb) describes both frozen-checkpoint evaluation and optional full 10-epoch training; `RUN_TRAINING = False` is the default. It checks out the recorded upstream SAM3 commit, installs the training extras, applies the recorded compatibility patch, and uses the project code for data conversion and evaluation. The original generated configuration and checkpoints are in the [teammate's experiment folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ); the reader needs permission to access them. The upstream SAM3 base checkpoint has separate provider access conditions. The notebook requires a CUDA device with BF16 support and enough storage for checkpoints and prepared data. The original run used an A100 with native BF16; PyTorch on the T4 checked here reported BF16 available through emulation but not natively, and SAM3 was not validated on that T4.

In evaluation mode, the recorded validation-selected LoRA checkpoint and threshold are used on the original 400 test plans; the expected foreground mIoU is approximately 0.7631. In training mode, a new 10-epoch run is created and selection is performed on validation before test evaluation. Keep output directories separate from the original checkpoints. The SAM3 notebook has been syntax-checked but has not been independently run end to end by this project handoff. Access, environment dependencies, GPU memory, and exact results therefore remain to be verified.

## Colab notebooks

- [U-Net D clean notebook](../notebooks/PlanSeg_UNetD_clean.ipynb): frozen evaluation by default, with optional full training or a short smoke run. The notebook pins an earlier source revision, so its exact cells and code revision should be checked before use.
- [SAM3 clean notebook](../notebooks/PlanSeg_SAM3_clean.ipynb): frozen evaluation by default, with optional full training. Base-model access and teammate checkpoints must be configured manually.

The notebooks have been checked for Python syntax and have no cached outputs, but they have not been executed end to end in Colab. The existing cached notebooks remain available for reference. A passing syntax check is not evidence of runtime reproducibility.
