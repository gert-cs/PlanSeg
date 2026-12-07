# PlanSeg Technical Report

> Historical experiment notes. The team’s final testing and evaluation section is reserved in [FINAL_EVALUATION.md](FINAL_EVALUATION.md).

## Objective and approach

Floor plans encode structural elements using thin lines, symbols, and enclosed areas. PlanSeg assigns each pixel to background, wall, door, window, or room. We evaluate a learned segmentation model, compare it with a classical image-processing approach, and examine training data selection and augmentation.

The learned model in the earlier experiments below is U-Net with an ImageNet-pretrained ResNet34 encoder. RGB inputs use ImageNet normalization and the output is a five-class mask. The classical method uses thresholding and morphological operations to estimate structural regions. The later SAM3 LoRA full-test result is reported in the [README](../README.md#test-set-comparison).

## Data and evaluation

Prepared 512-pixel data: [project data folder](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv). The folder is configured for anyone with the link to view; instructor-side access should still be checked.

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

## Discussion: exploratory error analysis

We inspected the three highest- and 15 lowest-scoring U-Net D plans from the original 400-plan test set, including original images, ground truth, and predictions. The cases were selected by score, not sampled randomly, so their frequency cannot be generalized to the test set. The analysis below concerns U-Net D; nine selected SAM3 examples are available, but per-image predictions for all 400 were not found. [Case images](../README.md#u-net-d-best-and-worst-test-cases), [aggregate counts](../results/case_review/unet_d_400_exploratory_metrics.json), and the [analysis script](../scripts/analyze_unet_predictions.py) are available. The script requires the per-plan prediction arrays; these are not currently in the repository.

**Incomplete annotations and scope.** Plan 7705 has a confirmed incomplete source annotation: it contains only wall polygons and no door, window, or room annotations. The source wall-edge audit did not flag the missing categories. The team's visual review also identified annotation problems in 1319 and 9223; the precise corrections have not been independently verified. In 1319, the prediction covers an additional dwelling area outside the annotated area. Such a disagreement can reflect either annotation scope or model behavior, and does not by itself establish which is correct.

Plan 6269 has no room pixels in its GT mask, while the model predicts a large room region. Its per-image foreground mIoU increases from 0.4917 to 0.6557 when the room class is omitted. This supports sensitivity to the existing mask, but does not by itself prove an annotation error or establish the model's true accuracy. Across all 400 masks, exactly two have zero room pixels: 6269 and 7705. Three have zero door pixels, two have zero window pixels, and none have zero wall pixels. A class absent from a mask is not automatically missing incorrectly, and these counts cannot detect partially missing annotations. They do not establish how often room annotations are incomplete relative to other classes.

**Multiple views and projection lines.** One hypothesis is that plans with several floors or views and lines projected from below the cutting plane can be confused with the walls of the current floor. Several low-scoring cases, including 5135, 6652, 4707, and 9223, show multiple views or dense overlapping information. In 6652 the model predicts an extended room region where the GT marks a much smaller area. These cases are consistent with a possible view or boundary interpretation problem, but the 512-pixel images alone do not establish which lines are below-cut-plane projections or whether they caused each error. A controlled review of original drawings and annotation rules is needed.

**Exterior regions and drawing boundaries.** A second hypothesis is that an exterior boundary continuing toward the image frame can appear to enclose an interior region, particularly when surrounding context is missing. Room predictions extend outside some GT regions, including 3527 and 6652, but the present review has not established that a line reaches the drawing frame and causes the extension in these cases. The image alone may also be ambiguous to a human reader. This hypothesis remains plausible but unverified; it should be checked against uncropped source drawings and their annotations.

**Multiple dwellings.** A third hypothesis is that, when a sheet shows multiple units, the annotation may cover only a selected unit while the model predicts additional units. Plan 1319 is consistent with this pattern: the model predicts regions in an additional unit that the GT leaves unmarked. The team identified an annotation issue there, but the intended annotation scope has not been independently established. This observation does not show how often the pattern occurs.

**Alternative metrics.** On the original 400 plans, dataset-level IoU is 0.7750 for wall, 0.6886 for door, 0.7602 for window, and 0.9375 for room. The mean of wall, door, and window IoU is 0.7413; the four-class mean is 0.7903. Removing room from the average reduces the score because room has the highest IoU; it does not prove that the remaining labels are complete. Predictions for wall, door, or window on pixels labeled room still count as false positives for those three classes.

For a complementary underprediction-only view, class recall is 0.8737 for wall, 0.8116 for door, 0.8488 for window, and 0.9734 for room. Mean recall is 0.8447 for wall/door/window and 0.8769 for all four classes. Recall measures recovery of labeled pixels, ignores false positives, and cannot reveal missing ground-truth regions; it must not replace IoU. The metrics are based on accumulated pixel counts before class averaging and describe this test set, not instance-level detection. See the [7705 sensitivity analysis](../README.md#appendix-7705-sensitivity-analysis) for the 399-plan calculation.

## Limitations and future work

- The 24-epoch experiments have one seed each and no independent test evaluation. Repeat seeds and use a newly held-out set not involved in auditing before making general claims.
- Equal epochs do not mean equal optimization steps with different training-set sizes. Match steps and control selection in a follow-up.
- Padding rotates along with the drawing in D4 training. This is a possible input-distribution difference, not an established explanation. Examine padding and resolution separately.
- Door and window pixels are relatively rare and thin. Higher-resolution inputs, loss reweighting, or boundary-oriented evaluation are potential follow-ups, not tested improvements here.
- Some annotations are incomplete or misplaced. Differences against a mask require source-image and annotation review.
- The SAM3 test results and configuration are available, but independent access and an end-to-end GPU reproduction remain unverified.
