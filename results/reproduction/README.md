# U-Net D reproduction checks

On 2026-12-08, an isolated Colab T4 session evaluated the team's saved U-Net D checkpoint on all 400 original prepared test plans using `python -m unet.evaluate --split test_original_400`. The checkpoint MD5 was `a306586ed4e63239ab0ea733e7ba9709`. The [result JSON](unet_d_colab_t4_original_test.json) records foreground mIoU 0.7903, matching the team result to the reported four decimals. The session used Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, segmentation-models-pytorch 0.3.3, NumPy 2.4.6, and Pillow 13.0.0. The 16 existing unit tests passed in that session.

A separate short training-loop check on the T4 used four real training plans in two batches and two validation plans, starting from the saved D checkpoint. It completed one epoch and wrote separate best/last checkpoints in temporary storage. This verifies the loop and checkpoint writing for this small case; it is not a 24-epoch retraining run, does not verify ImageNet initialization, and its metrics are not comparable to the full experiment.

For comparison, a local macOS arm64 CPU inference run over the original 400 plans produced foreground mIoU 0.79032094. The local execution used Python 3.12.10, PyTorch 2.10.0, torchvision 0.25.0, segmentation-models-pytorch 0.3.3, NumPy 2.2.6, and Pillow 11.3.0. Hardware and floating-point differences mean results need not be bitwise identical.

The data and checkpoint were staged separately for the checks. Neither clean Colab notebook has been executed end to end, and SAM3 has not been independently rerun. The T4 session reported compute capability 7.5: the installed PyTorch reported BF16 support when emulation was included, but reported no native BF16 support. The original SAM3 run used an A100 with native BF16.
