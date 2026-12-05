# PlanSeg: Floor Plan Semantic Segmentation

PlanSeg is a CS 5330 Pattern Recognition and Computer Vision team capstone that segments floor plans into background, walls, doors, windows, and rooms. It compares a classical image-processing approach with a U-Net and explores data selection and geometric augmentation.

## Results and documentation

The [technical report](docs/REPORT.md) describes methods, evaluation, results, limitations, and contributions. On the original 400-image test split, the earlier 3-epoch U-Net obtained foreground mIoU 0.619 and the classical method 0.301. A later 24-epoch exploratory comparison obtained validation mIoU 0.7613 without augmentation and 0.7225 with random rotation and reflection on 371 audited plans. These use different experiments and splits; the 24-epoch models have not been evaluated on an independent test set.

## Data

- Original dataset: [CubiCasa5K on Zenodo](https://zenodo.org/records/2613548). Check its license before reuse.
- Prepared 512-pixel images and masks: see the [technical report](docs/REPORT.md) for the project data link and current access status.
- Data interface: [`data_pipeline/handoff/`](data_pipeline/handoff/).

The original split contains 4,200 training, 400 validation, and 400 test plans. The default audited policy selects 3,838 / 371 / 373 respectively. It excludes candidate problem cases and duplicates without modifying source labels; not all candidates are confirmed errors. Auditing used the full dataset, so filtered validation and test sets are not independent held-out evaluations. Images are resized preserving aspect ratio to a 512-pixel long edge, then padded on the right and bottom. Mask IDs are 0 background, 1 wall, 2 door, 3 window, 4 room. The prepared folder has `train`, `val`, and `test`, each with `images/` and `masks/` PNG files.

## Setup and reproduction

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

## Repository guide

- `notebooks/`: Phase 2 U-Net and 24-epoch training with live-loss curves. The Phase 2 notebook expects the deduplication list described inside it.
- `data_pipeline/handoff/`: dataset loading, selection policies, paired transforms, manifest, and standalone data-interface notebook.
- `docs/REPORT.md`: evaluation, analysis, limitations, and team contributions; `docs/EXPERIMENTS_SUMMARY_ZH.md`: Chinese handoff of recent experiments.
- `docs/label_spec_v2_category_map.json` and `scripts/planseg_labels.py`: annotation mapping and mask generation helpers.
- `scripts/colab_dedup.py`: duplicate-screening helper. `scripts/colab_cell7_test.py` and `scripts/colab_cell8_test_analysis.py`: earlier U-Net test evaluation and analysis.
- `results/`: selected earlier metric summaries; the report includes the 24-epoch comparison curve.

Full datasets and model checkpoints are not stored in Git. Some Phase 2 method code remains in team Colab notebooks; access and complete reproduction of every method still need verification.
