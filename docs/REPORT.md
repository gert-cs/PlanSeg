# PlanSeg Technical Report

## Objective and approach

Floor plans encode structural elements using thin lines, symbols, and enclosed areas. PlanSeg assigns each pixel to background, wall, door, window, or room. We evaluate a learned segmentation model, compare it with a classical image-processing approach, and examine training data selection and augmentation.

The learned model is U-Net with an ImageNet-pretrained ResNet34 encoder. RGB inputs use ImageNet normalization and the output is a five-class mask. The classical method uses thresholding and morphological operations to estimate structural regions. SAM was explored, but available records are insufficient for a comparable full-test result.

## Data and evaluation

Prepared 512-pixel data: [project data folder](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv). Access is currently restricted while the read-only link permission is being resolved; the link alone does not guarantee access.

CubiCasa5K contains 5,000 floor plans. Its original split has 4,200 training, 400 validation, and 400 test plans. SVG annotations are converted to class-index masks. Images retain aspect ratio when resized to a 512-pixel long edge, with padding on the right and bottom. This retains the full drawing, but small features can become difficult to resolve and padding occupies part of the input.

We calculate class intersection over union (IoU) from a confusion matrix accumulated across the split. Foreground mIoU is the mean of wall, door, window, and room IoU, excluding background. This makes weak small classes more visible than pixel accuracy alone.

Data auditing identified candidate label issues and near-duplicates. The audited training set contains 3,838 images, and the common audited validation subset contains 371. Filtering is an experimental selection strategy, not proof that every excluded annotation is wrong. The audit used all 5,000 plans, including validation and test, so audited subsets are not independent held-out data.

## Earlier test evaluation

The Phase 2 results below use the original 400-image test set and the earlier evaluation setup. The U-Net was trained for three epochs on 4,172 de-duplicated training plans; validation mIoU selected its checkpoint. These results precede the later full-dataset audit.

| Method | Foreground mIoU | Wall IoU | Door IoU | Window IoU | Room IoU |
|---|---:|---:|---:|---:|---:|
| Classical image processing | 0.301 | 0.410 | 0.039 | 0.066 | 0.690 |
| U-Net, 3 epochs | 0.619 | 0.670 | 0.372 | 0.524 | 0.911 |

The U-Net outperformed the classical method in this evaluation. Door IoU was its weakest class; door precision was 0.785 and recall 0.414, indicating many missed door pixels. Small structures and imperfect source annotations limit interpretation. Metric summaries: [classical](../results/classical_final/test_metrics.json), [U-Net](../results/exp1_smp_unet_baseline_v2/metrics_test.json).

## Three-epoch exploratory comparison

Four new runs used 3,838 audited training plans and the same 371-plan audited validation set. The earlier checkpoint was re-evaluated on the same validation subset, but was trained on a different dataset. Each new run used seed 42 and was evaluated at each epoch. The best checkpoint is shown.

| Configuration | Best epoch | Validation foreground mIoU |
|---|---:|---:|
| Earlier pretrained ResNet34 U-Net, no augmentation | 3 (earlier run) | 0.6388 |
| Audited, pretrained ResNet34 U-Net, no augmentation | 3 | 0.5885 |
| Audited, pretrained ResNet34 U-Net, random D4 | 2 | 0.5554 |
| Audited, ResNet34 without pretrained weights, random D4 | 3 | 0.4728 |
| Audited, plain U-Net without ResNet34, random D4 | 3 | 0.3594 |

These are short exploratory runs, not evidence that any method is universally superior. The earlier model differs in training data and was trained separately; the two non-pretrained architectures also differ in model design. Three epochs can be insufficient for convergence.

## 24-epoch exploratory comparison

All three runs used batch size 8, Adam with learning rate 0.001, cross-entropy, seed 42, and the same pretrained U-Net. Best checkpoints were selected on the same 371 audited validation plans. Random D4 transforms image and mask together using right-angle rotations and reflections, sampling one view per original plan per epoch.

| Training data | Augmentation | Train plans | Best epoch | Validation mIoU | Wall | Door | Window | Room |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Audited | None | 3,838 | 22 | 0.7613 | 0.7580 | 0.6417 | 0.7097 | 0.9360 |
| Audited | Random D4 | 3,838 | 22 | 0.7225 | 0.7128 | 0.5884 | 0.6591 | 0.9295 |
| Original | None | 4,200 | 23 | 0.7626 | 0.7620 | 0.6389 | 0.7129 | 0.9368 |

![Training and validation curves](figures/curves_24epoch.png)

In this single-seed comparison, random D4 produced lower foreground mIoU than the corresponding no-augmentation run. This does not establish that augmentation is generally harmful. The augmented checkpoint had lower validation cross-entropy even while foreground mIoU was lower: pixel-weighted loss and class-averaged IoU emphasize different things.

The original and audited no-augmentation runs have similar peak scores, but the original run has more training images and 1,080 more optimization steps over 24 epochs. Four common validation plans have known training duplicates in that original run. Excluding them yields 367-plan mIoUs of 0.7619, 0.7229, and 0.7632 in the same order; checkpoint selection still used all 371. These observations do not isolate the causal effect of filtering. Neither these scores nor the 367-plan recalculation is an independent test result.

## Limitations and future work

- The 24-epoch experiments have one seed each and no independent test evaluation. Repeat seeds and use a newly held-out set not involved in auditing before making general claims.
- Equal epochs do not mean equal optimization steps with different training-set sizes. Match steps and control selection in a follow-up.
- Padding rotates along with the drawing in D4 training. This is a possible input-distribution difference, not an established explanation. Examine padding and resolution separately.
- Door and window pixels are relatively rare and thin. Higher-resolution inputs, loss reweighting, or boundary-oriented evaluation are potential follow-ups, not tested improvements here.
- Some annotations are incomplete or misplaced. Differences against a mask require source-image and annotation review.
- SAM results and final code from all teammates require verification before a complete three-method comparison can be claimed.

## Team contributions

Based on available Phase 2 records, Guanyu Tao worked on the U-Net pipeline, evaluation, and analysis; Xueyan Zhang worked on the classical approach; Sicheng Liu worked on the SAM comparison. Teammates should verify and complete these descriptions and supply their final source notebooks and contribution details. Historical work was conducted in Colab, so this repository's commit history alone does not capture all contributions.
