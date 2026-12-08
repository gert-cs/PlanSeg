# PlanSeg: Floor Plan Semantic Segmentation

## Abstract

PlanSeg segments floor plans into background, walls, doors, windows, and rooms. We compare a classical image-processing baseline with two trained approaches: a ResNet34 U-Net and a LoRA-adapted SAM3 model. On the original 400-plan test set, the final U-Net D and SAM3 models obtain foreground mIoU of 0.7903 and 0.7631, respectively. The models differ in training data and setup, so this comparison does not isolate the effect of architecture. The test set contains confirmed annotation issues and was involved in earlier data auditing; results should be interpreted with those limitations in mind.

## Introduction

Floor plans represent walls, openings, and rooms with conventions that vary across drawings. Small doors and windows, overlapping views, and incomplete labels make pixel-level segmentation challenging. We study how well the approaches recover four foreground classes and examine cases where model predictions and the provided annotations disagree.

## Overview

The [technical report](docs/REPORT.md) contains historical methods, exploratory results, limitations, and a [discussion of possible error sources](docs/REPORT.md#discussion-exploratory-error-analysis). On the original 400-image test split, the earlier 3-epoch U-Net obtained foreground mIoU 0.619 and the classical method 0.301. A later 24-epoch exploratory comparison obtained validation mIoU 0.7613 without augmentation and 0.7225 with random rotation and reflection on 371 audited plans. These use different experiments and splits; the 24-epoch models have not been evaluated on an independent test set.

## Data

- Original dataset: [CubiCasa5K on Zenodo](https://zenodo.org/records/2613548). Check its license before reuse.
- Prepared 512-pixel images and masks: [shared data folder](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv). The folder is configured for link-viewing; instructor-side access should still be checked.
- Data interface: [`data_pipeline/handoff/`](data_pipeline/handoff/).
- Documentation: [Data Card](docs/DATA_CARD.md), [Model Card](docs/MODEL_CARD.md), and [Reproducibility Guide](docs/REPRODUCIBILITY.md).

The original split contains 4,200 training, 400 validation, and 400 test plans. The default audited policy selects 3,838 / 371 / 373 respectively. It excludes candidate problem cases and duplicates without modifying source labels; not all candidates are confirmed errors. Auditing used the full dataset, so filtered validation and test sets are not independent held-out evaluations. Images are resized preserving aspect ratio to a 512-pixel long edge, then padded on the right and bottom. Mask IDs are 0 background, 1 wall, 2 door, 3 window, 4 room. The prepared folder has `train`, `val`, and `test`, each with `images/` and `masks/` PNG files.

## Methods

### Task and preprocessing

Each input is a floor-plan image and each output is a five-class semantic mask. Source vector annotations are mapped to background, wall, door, window, and room. Prepared images preserve aspect ratio, are resized to a 512-pixel long edge, and are padded on the right or bottom to 512 × 512. The mask uses the same coordinates and integer class IDs. The data interface applies the selected training/validation policy without changing the source labels.

The [label generator](scripts/planseg_labels.py) paints region polygons first, structural polygons next, and openings last; later layers overwrite earlier ones. The room label includes `Space Outdoor` and `Door None`, so it is not limited to indoor rooms. [The data interface](data_pipeline/handoff/planseg_data.py) reads the [selection manifest](data_pipeline/handoff/planseg_manifest.json), pairs images and masks, and returns RGB floats in 0–1 with integer masks. [U-Net normalization](unet/model.py) applies ImageNet mean and standard deviation once. The [Data Card](docs/DATA_CARD.md) documents counts, license, and label limitations.

### Classical image processing

The classical method uses thresholding and morphological operations to find candidate walls and openings and estimate room regions. It produces the same five class IDs as the learned models. The implementation and evaluation commands are in [classical](classical/); it serves as a reference rather than a trained model.

The [implementation](classical/model.py) converts RGB to grayscale, applies Otsu-based thresholding and morphology to form walls and gap candidates, estimates interior regions through flood filling or a convex-hull fallback, and classifies opening candidates using their darkness. Parameters are defined in the same file. This is a deterministic rule-based baseline, not a checkpoint trained using epochs.

### U-Net D

U-Net D uses a U-Net decoder and an ImageNet-pretrained ResNet34 encoder. It normalizes RGB inputs using ImageNet statistics and predicts five per-pixel class logits. The run used the audited selection of 3,838 training and 371 validation plans, with no geometric augmentation.

Training used batch size 8, AdamW with learning rate 0.0003 and weight decay 0.0001, mixed precision, one warmup epoch, and cosine learning-rate decay. The objective adds cross-entropy to soft Dice loss averaged over the four foreground classes. Training ran for 24 epochs; the checkpoint with the best validation foreground mIoU was selected. The original notebook did not fix a seed, so this is a single run, not an estimate of run-to-run variability.

The exact [model and normalization](unet/model.py), [training loop and scheduler](unet/train.py), [configuration](unet/configs/exp_D.json), and [loss implementation](unet/losses.py) are available. For class `c`, soft Dice uses `(2 * sum(p_c * y_c) + 1) / (sum(p_c) + sum(y_c) + 1)`; probabilities and one-hot targets are summed across batch and spatial dimensions. The loss is cross-entropy plus one minus the average Dice of classes 1–4. The trainer writes the best validation checkpoint and a resumable last checkpoint.

### SAM3 LoRA

SAM3 fine-tuning used 500 training plans and 50 validation plans selected by drawing style with seed 42; testing used the original 400-plan test split. The reconstructed split matches the [original manifest](results/sam3_lora/splits.json) in all IDs and their order. For training, each connected component of a foreground class mask is converted into a COCO-style instance mask and bounding box.

The run adapted SAM3 using LoRA with rank 16 and alpha 32. It trained for 10 epochs on an A100 using batch size 1, AdamW with learning rate 0.0001 and weight decay 0.01, and BF16 mixed precision. The recorded SAM3 configuration uses resolution 1008 and includes box, classification, mask, and Dice loss components. These losses differ from U-Net's objective, so their raw loss values are not comparable.

For validation, epochs 5 and 10 and confidence thresholds 0.25 and 0.5 were compared on the 50 validation plans. Epoch 10 and threshold 0.5 had the highest validation foreground mIoU and were frozen for the 400-plan test. The evaluator uses the text prompts `wall`, `door`, `window`, and `room`: for overlapping masks it keeps the class with the highest confidence at each pixel, and labels pixels below threshold as background. It does not use ground-truth clicks or boxes at test time. The unmodified SAM3 baseline was independently threshold-selected on the same validation subset.

The [split builder](sam3_planseg/build_splits.py), [mask-to-instance conversion](sam3_planseg/convert_train.py), [LoRA adaptation](sam3_planseg/planseg_lora.py), and [evaluator](sam3_planseg/evaluate.py) implement these steps. The [recorded selection](results/sam3_lora/selection.json) and [test metrics](results/sam3_lora/test_epoch10_threshold0.5.json) preserve the reported result. The original generated training configuration and checkpoints are in the shared experiment folder; their access and the SAM3 upstream base weights must be configured separately.

### Metrics and comparison

For dataset-level evaluation, pixel counts are summed into a confusion matrix over the full test set. For each class, IoU is the intersection of predicted and labeled pixels divided by their union; foreground mIoU is the mean of the four foreground class IoUs. Per-image case scores use a different aggregation, described below. The models differ in architecture, training size, and optimization settings, so the comparison does not isolate architecture or data efficiency.

See the [implementation guide](docs/IMPLEMENTATION.md), [SAM3 source archive](sam3_planseg/README.md), and [original SAM3 experiment folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ). The folder includes checkpoints, configurations, split lists, and nine selected example predictions. Access has been verified for the project account, but independent access and an end-to-end rerun have not been verified.

### Run evaluation or training

After installing dependencies and setting the paths in the [Reproducibility Guide](docs/REPRODUCIBILITY.md), the U-Net D result can be checked without training:

```bash
python -m unet.evaluate --checkpoint "$UNET_CHECKPOINT" --data-root "$DATA_ROOT" \
  --split test_original_400 --out "$OUTPUT_ROOT/unet_original_test.json"
```

To reproduce the training process, run the full recorded configuration:

```bash
python -m unet.train --config unet/configs/exp_D.json \
  --data-root "$DATA_ROOT" --out-root "$OUTPUT_ROOT"
```

The [one-epoch smoke configuration](unet/configs/exp_D_smoke.json) is only a short pipeline test and does not reproduce the final model. Use a fresh output directory: the trainer resumes when an existing `last.pt` is present. For SAM3, see the [clean notebook](notebooks/PlanSeg_SAM3_clean.ipynb) and the [SAM3 reproduction instructions](docs/REPRODUCIBILITY.md#sam3-lora-evaluation-and-full-training).

## Results

Owner: Xueyan Zhang. The code is in `unet/`, the tests in `tests/`, and the run results in `results/unet_phase3/`. It reads data through the shared data interface in `data_pipeline/handoff` and does not change it.

### Test-set comparison

The results below use the original 400 test plans. The models differ in training data and procedure; see the [discussion](#discussion) and [limitations](#limitations) when interpreting the comparison.

| Method | Foreground mIoU |
|---|---:|
| Classical image processing | 0.301 |
| Earlier U-Net, 3 epochs | 0.619 |
| U-Net D | 0.7903 |
| SAM3, zero-shot text prompts | 0.0977 |
| SAM3 LoRA | 0.7631 |

On the original 400-plan test set, the same set used in Phase 2, foreground mean IoU went from 0.619 to 0.790. Doors improved the most.

The final U-Net D result includes all 400 plans, including `high_quality_architectural_7705`, whose source annotation is incomplete. This makes the comparison against its ground truth unfair for that case. The final SAM3 LoRA result on the same original 400-plan set is foreground mIoU 0.7631; see [the SAM3 notebook](https://drive.google.com/file/d/14H5g0zf3hr-8tCi-r1hzM8BSRwyJsZXA/view) for its evaluation and text-prompt fusion policy.

| Class | Earlier U-Net | U-Net D | SAM3 LoRA |
|---|---:|---:|---:|
| wall | 0.670 | 0.775 | 0.761 |
| door | 0.372 | 0.689 | 0.626 |
| window | 0.524 | 0.760 | 0.748 |
| room | 0.911 | 0.938 | 0.917 |
| mean (4 classes) | 0.619 | 0.790 | 0.763 |

The SAM3 zero-shot number applies only to the recorded text prompts, threshold selection, and mask-fusion policy; it is not a general measure of SAM3's capabilities. Its [test metrics](results/sam3_lora/test_epoch0_threshold0.25.json), the [LoRA test metrics](results/sam3_lora/test_epoch10_threshold0.5.json), and [validation selection](results/sam3_lora/selection.json) are available. Nine selected SAM3 examples have [per-image metrics](results/sam3_lora/selected_case_metrics.csv); these examples are not the best and worst across all 400 plans.

By drawing style on the same 400 plans: clean 0.840, colorful 0.821, architectural 0.770. On the cleaned 373-plan test subset the score is 0.797. That subset is filtered from the original test set, so it is a reference number and not a new independent test.

### Training loss curves

The following plots show training loss for the two final models, U-Net D and fine-tuned SAM3. Loss is not test performance, and the two models use different loss functions and scales.

<table>
  <tr><th>U-Net D</th><th>SAM3 LoRA</th></tr>
  <tr>
    <td><img src="results/training_curves/phase3_unet_d_loss.svg" alt="U-Net D training loss over 24 epochs"></td>
    <td><img src="results/training_curves/sam3_lora_loss.svg" alt="SAM3 LoRA training loss over ten epochs"></td>
  </tr>
</table>

SAM3 values are the last logged cumulative averages in each epoch, through zero-based batch 480 of 500, rounded as printed. They are not complete-epoch averages. Data were extracted from the [shared SAM3 notebook](https://drive.google.com/file/d/14H5g0zf3hr-8tCi-r1hzM8BSRwyJsZXA/view). See the [appendix](#appendix-experimental-training-curves) for other experimental runs, data, and plotting code.

### U-Net D: best and worst test cases

The table ranks individual plans by foreground mIoU on the original 400-plan test set. For each image, classes with an empty prediction-and-ground-truth union are excluded. This per-image score differs from the dataset-level score, which first accumulates pixel counts across images.

| Datapt# | Group | Rank | Per-image mIoU |
|---|---|---:|---:|
| colorful_3598 | Best | 1 | 0.9607 |
| high_quality_8230 | Best | 2 | 0.9468 |
| high_quality_architectural_1856 | Best | 3 | 0.9427 |
| high_quality_architectural_7705 | Worst | 1 | 0.1168 |
| high_quality_architectural_3527 | Worst | 2 | 0.3308 |
| high_quality_architectural_5135 | Worst | 3 | 0.3532 |

![U-Net D best three test cases, original image, ground truth, and prediction](results/case_review/unet_d_best.png)

![U-Net D worst three test cases, including the incompletely annotated 7705](results/case_review/unet_d_worst.png)

The ground-truth and prediction panels blend 20% of the original image with 80% of the colored mask. The original annotation for 7705 contains only seven wall polygons and no door, window, or room annotations. Its low score therefore reflects incomplete ground truth as well as any model errors; it is not a fair assessment of that case. The wall-edge audit did not detect this missing-annotation problem. The later default audited selection explicitly excludes 7705, but automatic data-quality detection needs improvement. Other annotation issues may remain undetected; their frequency and severity are unknown. See the [7705 sensitivity analysis](#appendix-7705-sensitivity-analysis).

## Discussion

We inspected the three highest- and 15 lowest-scoring U-Net D test plans. These cases were selected by score rather than sampled randomly, so they cannot establish how common a failure mode is. Nine selected SAM3 examples are available, but predictions for all 400 plans were not found, so the same SAM3 ranking is unavailable.

**Incomplete annotations.** Plan 7705 has a confirmed incomplete source annotation. In 6269, the GT mask has no room pixels; omitting room changes its per-image mIoU from 0.4917 to 0.6557. This shows sensitivity to the provided mask, but does not by itself establish the correct annotation or true model accuracy. The team also identified annotation problems in 1319 and 9223; the exact corrections have not been independently verified.

**Multiple views and projection lines.** Several low-scoring images, including 5135 and 6652, contain multiple views or dense linework. Lines projected from below a cutting plane might be confused with walls on the current floor. The available images do not establish which specific lines are projection lines or whether they caused the prediction errors.

**Exterior boundaries.** A boundary that continues toward the drawing frame may make outdoor space appear enclosed when surrounding context is missing. In 3527 and 6652, predicted room areas extend beyond the GT, but this observation does not establish that a frame-reaching boundary caused the difference. Source drawings and annotation rules are needed to test the hypothesis.

**Multiple dwellings.** A sheet may show several dwellings while annotations cover only a selected unit. In 1319, the model predicts an additional dwelling area that the GT leaves unmarked. The intended annotation scope still needs independent confirmation; this one case cannot establish prevalence.

**Alternative evaluation.** Across all 400 plans, wall/door/window mIoU is 0.7413, compared with 0.7903 when room is included; room is the highest-scoring class. Wall/door/window mean recall is 0.8447. Recall measures labeled pixels recovered and ignores extra predictions, so it complements rather than replaces IoU. Exactly two GT masks have no room pixels, but this count does not detect partial omissions or establish that every absence is an error.

The full [exploratory analysis](docs/REPORT.md#discussion-exploratory-error-analysis) includes class-level results and provenance. These hypotheses need systematic review of source drawings, annotation conventions, and a representative sample before causal conclusions are drawn.

## Limitations

The original test set was involved in earlier data auditing and includes known annotation errors. The model comparisons use different training setups and single runs. SAM3 checkpoints and configurations are in the shared experiment folder, but independent access and a full reproduction remain unverified. The effect of removing 7705 is reported separately in the [appendix](#appendix-7705-sensitivity-analysis); it is not an estimate of the unknown true score.

## Individual contributions

- **[Guanyu Tao](https://github.com/gert-cs):** Set up the U-Net pipeline; investigated, cleaned, and analyzed the dataset; and designed and ran the exploratory 3-epoch and 24-epoch comparisons.
- **[Xueyan Zhang](https://github.com/harperz567):** Designed the classical baseline pipeline, ran and analyzed the baseline experiments, and continued the U-Net experiments through the final A, C, and D runs.
- **[Sicheng Liu](https://github.com/LSC0016):** Built the SAM pipeline, fine-tuned SAM3 with LoRA, and analyzed the SAM3 results.

## Implementation guide

See [implementation and data documentation](docs/IMPLEMENTATION.md) for architecture, preprocessing, data structure, dependencies, and reproducibility limits. The SAM3 source and shared runtime artifacts are documented in [SAM3 source archive](sam3_planseg/README.md). The [test-set comparison](#test-set-comparison) summarizes the final evaluation results.

## Setup and reproduction

Two clean Colab notebooks are provided: [U-Net D](notebooks/PlanSeg_UNetD_clean.ipynb) and [SAM3 LoRA](notebooks/PlanSeg_SAM3_clean.ipynb). They contain no cached outputs and require the reader to configure data and weight paths. Both notebooks have been checked for syntax, but have not yet been run end to end in Colab. The archived notebooks retain their saved evidence where available.

The [organized Drive package](https://drive.google.com/drive/folders/1DeJ5XXdcG0aFkBCeSOHhNX0sCiz5lT0c) contains notebook copies, the U-Net checkpoint, selected results, and links to the external dataset and SAM3 artifacts. Access to the package and to each linked external folder must be checked separately.

Use a GPU runtime with Python, PyTorch, torchvision, NumPy, Pillow, matplotlib, and `segmentation-models-pytorch==0.3.3`. The notebooks install the latter and matplotlib; the runtime must provide the remaining packages. ImageNet weights may require a network download.

1. Make the prepared dataset folder available locally or mount Google Drive in Colab. Verify `train/images`, `train/masks`, `val/images`, and `val/masks` exist.
2. Open [`PlanSeg_runpod_24epoch_d4.ipynb`](notebooks/PlanSeg_runpod_24epoch_d4.ipynb) for the audited no-augmentation and D4 comparison, or [`PlanSeg_runpod_24epoch_original.ipynb`](notebooks/PlanSeg_runpod_24epoch_original.ipynb) for the original training set. These copies contain the de-identified manifest and no saved outputs or weights.
3. Before the configuration cell, set the input and output paths. For example, after mounting Drive in Colab:

   ```python
   import os
   os.environ['PLANSEG_DATA_ROOT'] = '/path/to/cubicasa5k_512_v2'
   os.environ['PLANSEG_RESULTS_ROOT'] = '/content/planseg-results'
   ```

4. Run the cells in order on a GPU. Training lasts 24 epochs, updates the loss plot every 25 steps, evaluates on 371 validation plans, and saves history, plots, and best checkpoints. The first notebook trains two models sequentially. D4 applies the same right-angle rotation and optional reflection to image and mask, sampling one view per plan per epoch.

The reported runs used RTX A5000, seed 42, batch size 8, Adam at 0.001, cross-entropy, and an ImageNet-pretrained ResNet34 U-Net. GPU and library differences may affect results. The shared copies replace the audit manifest with a de-identified manifest; selected sample IDs and order were checked, but these copies have not been retrained end to end.

### Classical method

Install `numpy`, `Pillow`, `scipy`, and `opencv-python-headless`. For a folder of prepared PNGs:

```bash
python -m classical.predict --images /path/to/test/images --output /tmp/planseg-predictions
python -m classical.evaluate --predictions /tmp/planseg-predictions --masks /path/to/test/masks
```

### SAM3

The extracted source and archived notebook are in `sam3_planseg/` and `notebooks/PlanSeg_SAM3_source.ipynb`. The original experiment configuration, split list, and checkpoints are in the [shared SAM3 folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ). Paths and provider-gated SAM3 base weights still need setup; see [SAM3 setup and verification status](sam3_planseg/README.md).

## Repository guide

- `classical/`: classical segmentation, prediction and evaluation.
- `unet/`: trainable U-Net, losses, metrics and configuration.
- `sam3_planseg/`: extracted SAM3 adaptation and evaluation source.
- `notebooks/`: Phase 2 U-Net and 24-epoch training with live-loss curves. The Phase 2 notebook expects the deduplication list described inside it.
- `data_pipeline/handoff/`: dataset loading, selection policies, paired transforms, manifest, and standalone data-interface notebook.
- `docs/REPORT.md`: historical evaluation, analysis, and limitations; `docs/EXPERIMENTS_SUMMARY.md`: team handoff of recent experiments.
- `docs/label_spec_v2_category_map.json` and `scripts/planseg_labels.py`: annotation mapping and mask generation helpers.
- `scripts/colab_dedup.py`: duplicate-screening helper. `scripts/colab_cell7_test.py` and `scripts/colab_cell8_test_analysis.py`: earlier U-Net test evaluation and analysis.
- `results/`: selected earlier metric summaries; the report includes the 24-epoch comparison curve.

Full datasets and model checkpoints are not stored in Git. Some Phase 2 method code remains in team Colab notebooks; access and complete reproduction of every method still need verification.

## U-Net implementation and reproduction

### Modules

| File | What it does |
|---|---|
| `unet/model.py` | Builds the U-Net and applies ImageNet normalization. The data interface does not normalize, so this is the only place it happens. |
| `unet/losses.py` | Cross entropy, class-weighted cross entropy and cross entropy + Dice. |
| `unet/metrics.py` | Confusion matrix, per-class IoU and Dice, and foreground mean IoU, with the same definitions as Phase 2. |
| `unet/train.py` | Training loop with mixed precision, warmup and cosine schedule, a checkpoint every epoch so a cut run can resume, best model by validation mIoU, and early stopping. |
| `unet/evaluate.py` | Scores a checkpoint on cleaned validation, cleaned test and the original 400-plan test, by class and by drawing style. |
| `unet/configs/exp_*.json` | Settings of runs A, C and D. Anything not listed uses the defaults in `train.py`. |

Each run folder in `results/unet_phase3/` has `config.json` and `history.json` with per-epoch scores, and run D also has `test_metrics.json`. The experiments were first run in `notebooks/PlanSeg_unet_phase3.ipynb` and the code was then moved into the modules. Running `evaluate.py` on the saved D model gives the same scores as the notebook.

### Setup, tests and reproduction

    python3 -m venv .venv
    source .venv/bin/activate
    pip install numpy torch pytest segmentation-models-pytorch
    python -m pytest tests -v

The 14 tests run on CPU and need no data. They check the metrics on hand-made examples, the losses, and a short training run with a tiny model that must save checkpoints and resume from them.

To reproduce run D on Colab, use a T4 GPU runtime, mount Google Drive, clone the repo, and run:

    python -m unet.train --config unet/configs/exp_D.json --data-root /content/drive/MyDrive/PlanSeg/data/cubicasa5k_512_v2 --out-root /content/drive/MyDrive/PlanSeg/results/unet_phase3
    python -m unet.evaluate --checkpoint /content/drive/MyDrive/PlanSeg/results/unet_phase3/r34_lr3e-4_ce_dice_24ep_noaug/best.pt --data-root /content/drive/MyDrive/PlanSeg/data/cubicasa5k_512_v2 --out results/unet_phase3/exp_D/test_metrics.json

Training takes about 50 minutes on a T4. The trained D model is too large for GitHub and is in the shared Drive folder at `PlanSeg/results/unet_phase3/r34_lr3e-4_ce_dice_24ep_noaug/best.pt`.

### Known issues

- Free Colab GPUs disconnect after a few hours. Training saves `last.pt` every epoch, so running the same command again continues from the last epoch.
- The README previously described run C as stopping at epoch 20, but its saved history records 24 epochs; confirm the run chronology with the contributor.
- The notebook runs did not fix a random seed. The modules use seed 42, so a new run can differ slightly from the numbers above.
- On a T4 with batch 8 we saw about 60 to 100 plans per second, model time only. The number depends on GPU warmup.
- After many hours, the Drive mount in Colab can go stale and files look missing. Remounting with `drive.mount('/content/drive', force_remount=True)` fixes it.

## Appendix: 7705 sensitivity analysis

The final U-Net D score above uses all 400 original test plans. As a diagnostic only, we removed 7705 and recalculated class IoUs from [pixel-level confusion matrices](results/case_review/unet_d_7705_confusion.json) summed over the remaining 399 plans. This does not correct its annotation and does not create an independent test set.

| Class | Original 400 | Excluding 7705: 399 |
|---|---:|---:|
| Wall | 0.7750 | 0.7757 |
| Door | 0.6886 | 0.6900 |
| Window | 0.7602 | 0.7614 |
| Room | 0.9375 | 0.9396 |
| Foreground mIoU | 0.7903 | 0.7917 |

Excluding this one case raises U-Net D foreground mIoU by approximately 0.00134, or 0.13 percentage points. This measures sensitivity to removing 7705, not the difference from the unknown true score: its corrected ground truth and the full extent of other labeling errors are not known. The 399-plan result is not directly comparable to SAM3's reported 400-plan result; SAM3's per-image prediction for 7705 was not available for this calculation.

## Appendix: Phase 3 U-Net experiments

All runs use a ResNet34 U-Net with ImageNet weights, AdamW, learning rate 3e-4, batch size 8, one warmup epoch then cosine decay, and mixed precision on a Colab T4. The best epoch is picked by foreground mean IoU on the cleaned validation set (371 plans).

| Run | Augmentation | Loss | Epochs | Best val mIoU | Door IoU |
|---|---|---|---|---|---|
| A | D4 reported; configuration needs verification | cross entropy | 15 | 0.725 | 0.567 |
| C | none | cross entropy | 24 recorded | 0.778 | 0.654 |
| D | none | cross entropy + Dice | 24 | 0.800 | 0.696 |

Run D is the final model. Run A was described as using D4, but its saved configuration does not specify augmentation; the run settings need confirmation. In the separate 24-epoch experiments in `notebooks/PlanSeg_runpod_24epoch_*.ipynb`, the single D4 run scored lower than the no-augmentation run. The CE + Dice run D scored about 2 points higher in mean IoU and 4 points higher on doors than C; these single runs do not isolate causality. D peaked at epoch index 15, the 16th epoch, and validation stayed approximately flat afterward while training loss continued to fall.

## Appendix: experimental training curves

These single-run exploratory experiments use different settings. The curves show training loss, not test performance.

![Exploratory U-Net training loss for three 24-epoch runs](results/training_curves/exploratory_unet_loss.svg)

![Phase 3 U-Net cross-entropy training loss for runs A and C](results/training_curves/phase3_unet_ce_loss.svg)

![Phase 3 U-Net cross-entropy plus Dice training loss for run D and a possible run B](results/training_curves/phase3_unet_ce_dice_loss.svg)

The short CE + Dice run is a possible B run found in shared storage; its identity and reason for stopping are unconfirmed. Only three epochs were recorded. The earlier 3-epoch ablation result files do not contain complete histories and are omitted. Extracted values and plotting code are available in [training curves](results/training_curves/) and [plot_training_curves.py](scripts/plot_training_curves.py).
