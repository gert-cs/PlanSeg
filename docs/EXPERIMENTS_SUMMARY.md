# PlanSeg: Recent Experiments and Team Handoff

## Key findings

On the same 371 audited validation plans, the 24-epoch model trained without augmentation obtained foreground mIoU **0.7613**, compared with **0.7225** using random rotations and reflections. The model trained without augmentation on the original unfiltered training set obtained **0.7626**. In this single comparison, no augmentation performed better; this does not establish that augmentation or filtering is generally ineffective.

## Three-epoch exploratory runs

| Configuration | Training data | Best validation mIoU |
|---|---|---:|
| Earlier pretrained ResNet34 U-Net, no augmentation | Earlier training set | 0.6388 |
| Pretrained ResNet34 U-Net, no augmentation | Audited | 0.5885 |
| Pretrained ResNet34 U-Net, random D4 | Audited | 0.5554 |
| ResNet34 without pretrained weights, random D4 | Audited | 0.4728 |
| Plain U-Net without ResNet34, random D4 | Audited | 0.3594 |

The four new runs used the same 371-plan validation subset. The earlier model was re-evaluated on that subset but used different training data. The pretrained D4 run peaked at epoch 2; the other new models peaked at epoch 3. Each configuration was run once, and three epochs may not be enough to converge.

## 24-epoch comparison

| Training set | Augmentation | Training plans | Best epoch | Validation mIoU | Wall | Door | Window | Room |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Audited | None | 3838 | 22 | 0.7613 | 0.7580 | 0.6417 | 0.7097 | 0.9360 |
| Audited | Rotation and reflection | 3838 | 22 | 0.7225 | 0.7128 | 0.5884 | 0.6591 | 0.9295 |
| Original, unfiltered | None | 4200 | 23 | 0.7626 | 0.7620 | 0.6389 | 0.7129 | 0.9368 |

All runs used an ImageNet-pretrained ResNet34 U-Net, cross-entropy, Adam at 0.001, batch 8, and seed 42. Best checkpoints were selected by mIoU on the same 371 validation plans. D4 randomly applies a right-angle rotation and optional reflection to each image and mask together. Each original plan is sampled once per epoch, so it does not produce eight times as many independent examples.

![Training and validation curves](figures/curves_24epoch.png)

The augmented run had lower validation cross-entropy but lower foreground mIoU; the metrics weight pixels and classes differently. The unfiltered run had more training images and optimization steps and contained known duplicates. After excluding four validation plans with known training duplicates, the three mIoUs were 0.7619, 0.7229, and 0.7632 respectively. Checkpoints were still selected on all 371 plans.

## What teammates need to know

1. See the [technical report](REPORT.md) for the full setup, data link, results, and limitations, and the [README](../README.md) for code and setup. Prepared-data access is currently restricted and needs to be resolved before sharing.
2. Inputs retain the full drawing: resize the long edge to 512 while preserving aspect ratio, then pad on the right or bottom. Padding may interact with rotation, but that explanation has not been tested.
3. These are single-seed validation results, not independent test scores. The full dataset was involved in the audit.
4. For a 50-epoch follow-up, record training loss, validation loss, foreground mIoU, and class IoUs each epoch, and save the best validation checkpoint. Control or report optimization steps when comparing data selections. A new test set that was not involved in filtering is needed for independent evaluation.
5. Use `data_pipeline/handoff/` for the shared interface. Class IDs are 0 background, 1 wall, 2 door, 3 window, and 4 room. The interface loads and transforms data; it does not prescribe a model or training loop.
