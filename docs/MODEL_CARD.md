# Model Card: PlanSeg U-Net D and SAM3 LoRA

## Overview and intended use

PlanSeg predicts five semantic labels for pixels in a prepared floor-plan image: background, wall, door, window, and room. The two learned models are U-Net D, with an ImageNet-pretrained ResNet34 encoder, and a LoRA-adapted SAM3 model. Their intended use is research and coursework on floor-plan segmentation. Predictions are not verified architectural drawings and require review before being used for design or construction.

## Model details

| Property | U-Net D | SAM3 LoRA |
|---|---|---|
| Architecture | U-Net, ResNet34 encoder, ImageNet initialization | SAM3 with LoRA, rank 16, alpha 32 |
| Model input | Prepared 512 × 512 RGB, scaled to 0–1 and ImageNet-normalized | Prepared plan; processor resolution 1008; four class text prompts |
| Output | Five-class pixel logits; argmax gives the mask | Class-specific masks fused by highest confidence; below-threshold pixels become background |
| Training data | 3,838 audited training plans | 500 original training plans, sampled by drawing style |
| Validation | 371 audited validation plans | 50 original validation plans, sampled by drawing style |
| Training | 24 recorded epochs, batch 8, AdamW, learning rate 3e-4, weight decay 1e-4, cross-entropy plus foreground Dice; no geometric augmentation | 10 epochs, batch 1, AdamW, learning rate 1e-4, weight decay 0.01, BF16; detection and mask losses |
| Selection | Best foreground mIoU on the audited validation set | Epoch 5 or 10 and threshold 0.25 or 0.5 selected on validation; selected epoch 10, threshold 0.5 |
| Source | [U-Net](../unet/), [configuration](../unet/configs/exp_D.json), [recorded run](../results/unet_phase3/exp_D/) | [SAM3 source](../sam3_planseg/), [split manifest](../results/sam3_lora/splits.json), [selection](../results/sam3_lora/selection.json) |

The U-Net notebook's original training run did not fix a seed; the module defaults to seed 42 for new runs. Re-training is not expected to reproduce identical weights. The SAM3 test uses fixed text prompts, not ground-truth points or boxes. Full settings and source links are in [Methods](../README.md#methods).

## Evaluation

Both final results below use the original 400-plan test split. IoU is computed per class from the pixel-level confusion matrix accumulated over the test split; foreground mIoU is the unweighted mean across wall, door, window, and room. This is different from averaging per-plan IoUs.

| Metric | U-Net D | SAM3 LoRA |
|---|---:|---:|
| Wall IoU | 0.7750 | 0.7612 |
| Door IoU | 0.6886 | 0.6260 |
| Window IoU | 0.7602 | 0.7478 |
| Room IoU | 0.9375 | 0.9173 |
| Foreground mIoU | 0.7903 | 0.7631 |

The models differ in training data, initialization, objectives, and evaluation procedure. These single runs cannot isolate the effect of architecture, data quantity, or training strategy. [U-Net metrics](../results/unet_phase3/exp_D/test_metrics.json) and [SAM3 metrics](../results/sam3_lora/test_epoch10_threshold0.5.json) contain the recorded results.

## Weights, code, and reproduction

- U-Net D checkpoint: [team Drive copy](https://drive.google.com/file/d/1RCMaxzOzYsX6Hu6y0ROWBoZG17LYUV2i/view). The local evaluation copy has MD5 `a306586ed4e63239ab0ea733e7ba9709`. Folder permissions may require the owner's authorization.
- SAM3 checkpoints and generated training configuration: [shared experiment folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ). Access is controlled by the contributor. The SAM3 base checkpoint is separately access-controlled by its provider; consult the [upstream SAM3 project](https://github.com/facebookresearch/sam3).
- [Reproduction instructions](REPRODUCIBILITY.md) distinguish frozen-weight evaluation, full training, and a short training smoke test. [U-Net clean Colab](../notebooks/PlanSeg_UNetD_clean.ipynb) and [SAM3 clean Colab](../notebooks/PlanSeg_SAM3_clean.ipynb) are provided; their Colab end-to-end execution has not yet been verified.

## Limitations

The test set was included in earlier data-quality review and is not completely independent of project analysis. Plan 7705 has an incomplete source annotation and remains included in the primary 400-plan scores. Other annotation issues may remain. Small doors and windows, complex drawings, and differences in annotation scope can affect results. The evaluation uses prepared 512-pixel inputs; performance on other drawing styles, resolutions, or downstream tasks has not been established.
