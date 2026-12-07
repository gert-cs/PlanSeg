# Implementation and data guide

## Problem and output

PlanSeg takes a raster floor plan and predicts a five-class pixel mask: background (0), wall (1), door (2), window (3), and room (4). Its objective is to compare structural floor-plan segmentation using image processing, a trained U-Net, and a SAM3 adaptation. Results should be interpreted against the annotation conventions, rather than as verified architectural ground truth.

## Data

The source dataset is [CubiCasa5K](https://zenodo.org/records/2613548); consult its license and terms before reuse. The [prepared image and mask folder](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv) contains:

```text
cubicasa5k_512_v2/
  meta.json
  train/{images,masks}/*.png
  val/{images,masks}/*.png
  test/{images,masks}/*.png
```

The original split contains 4,200 train, 400 validation, and 400 test plans. Images are scaled with aspect ratio preserved so the long edge is 512 pixels; the remaining right or bottom area is padded to 512 × 512. Masks are single-channel class indices, not color previews. The mapping helper is `scripts/planseg_labels.py`; the category table is `docs/label_spec_v2_category_map.json`.

The shared interface `data_pipeline/handoff/planseg_data.py` reads paired images and masks and applies frozen selection policies. Its default `audit391_dedup_source` keeps 3,838 train, 371 validation, and 373 test plans. `original` keeps the official counts. Filtered candidates are not necessarily confirmed annotation errors. The audit examined the full dataset, so audited subsets and the original test split are not completely independent of prior project analysis. See `data_pipeline/handoff/README.md` for transformations and the exact output contract.

## Implementations

### Classical segmentation

`classical/model.py` contains the team's previously used thresholding and morphology implementation. It extracts candidate walls and gaps, estimates interior areas, then maps output to the same five IDs. `classical/predict.py` reads RGB PNGs and writes class-index masks; `classical/evaluate.py` accumulates a five-class confusion matrix and foreground mIoU. See the root README for commands. Three previously documented test examples were checked against the earlier implementation; this is a smoke check, not a replacement for a final evaluation.

### U-Net

`unet/model.py` constructs the ImageNet-pretrained ResNet34 U-Net and performs ImageNet normalization. `unet/train.py` trains with the shared data interface, AdamW, warmup and cosine learning-rate schedule, mixed precision when available, early stopping and checkpointing. `unet/losses.py` implements CE, weighted CE and foreground CE + Dice; `unet/metrics.py` provides confusion and overlap metrics. `unet/evaluate.py` evaluates a frozen checkpoint by split and drawing style. `unet/configs/` holds experiment settings. Preprocessing and normalization must not be applied twice.

The U-Net D checkpoint is available in the team Drive separately. Its checkpoint was evaluated again locally against the prepared original test images; the global results matched the saved metrics. Hardware and software versions affect exact numerical reproducibility. The original notebook runs did not fix a random seed, while the module defaults to seed 42.

### SAM3

`sam3_planseg/` contains code extracted from the teammate's executed notebook, including the LoRA model, COCO conversion, evaluator, visualizer and config transformation. The notebook uses fixed text prompts for wall, door, window and room during evaluation; it does not supply test-label-derived boxes or clicks. The generated and resolved run configurations and epoch 5/10 checkpoints are in the [shared experiment folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ); the earlier input template has not been located. The source archive is not an independently verified end-to-end reproduction.

## Checks

The U-Net CPU unit suite tests losses, metrics and checkpoint/resume behavior. The classical command-line tools were run on three stored test examples and compared against earlier per-image reference results. The SAM3 extracted scripts were syntax-checked only. Full GPU retraining, independent access to the shared SAM3 checkpoints, and teacher-side data access remain to be checked.
