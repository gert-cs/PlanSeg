# SAM3 LoRA source archive

The source files in this directory were extracted from the team's shared SAM3 notebook, which contains the completed training and evaluation procedure. They are provided to make the implementation inspectable and portable. The notebook uses SAM3 commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`, a CUDA GPU with BF16 support, the SAM3 base checkpoint, and the prepared PlanSeg data. The training run used 500 train plans, 50 validation plans, rank 16 and alpha 32 LoRA, AdamW at 1e-4, and 10 epochs. The original code samples plans by drawing style with seed 42.

## Files

- `planseg_lora.py`: LoRA layers, model construction, trainable-parameter selection and the recorded single-GPU trainer compatibility patch. Copy it into `sam3/sam3/planseg_lora.py` inside the checked-out upstream SAM3 repository.
- `patch_upstream_mlp.py`: apply the notebook’s recorded MLP compatibility patch to the pinned upstream checkout.
- `build_splits.py`: recreate the 500/50/400 selection from the prepared `meta.json` with `python -m sam3_planseg.build_splits --meta /path/to/meta.json --output /tmp/splits.json`. The reconstructed lists matched the original shared [split manifest](../results/sam3_lora/splits.json), including order.
- `convert_train.py`: convert the selected 500 class-index training masks into COCO instance masks and boxes. Arguments: `<prepared_data_root> <output_coco_root> <splits.json>`.
- `build_config.py`: derive the 500-plan training configuration from the original `planseg_runpod.yaml`. Arguments: `<original_yaml> <output_yaml> <run_dir> <coco_root> <base_checkpoint> <sam3_repo>`.
- `evaluate.py`: evaluate a checkpoint with text prompts and global pixel metrics. Arguments: `<prepared_data_root> <experiment_output> <base_checkpoint> <val|test> <checkpoint_epoch_or_0> <threshold...>`. It expects `splits.json` and saved checkpoints at paths defined by the notebook. Checkpoint 0 means the unmodified base model.
- `selection.json`: epoch and threshold choices recovered from the notebook validation output. This minimal file is sufficient for `visualize_samples.py`; it is not a final results report.
- `visualize_samples.py`: generate per-plan reference, zero-shot and fine-tuned predictions. It expects `selection.json`, `splits.json`, the base and fine-tuned checkpoints, and the same dataset structure. Its filenames are passed after the three positional paths.
- [`notebooks/PlanSeg_SAM3_source.ipynb`](../notebooks/PlanSeg_SAM3_source.ipynb): original orchestration source, with saved cell outputs removed. It assumes the original RunPod directory and Drive remote; paths and environment setup must be adapted before use.

## Shared artifacts and verification status

The [shared SAM3 experiment folder](https://drive.google.com/drive/folders/1mc8QASlI1VnroD7ivI8NZVy5XUBQchDJ) contains the generated training configuration, resolved run configuration, original `splits.json`, evaluation files, and [epoch 5 and 10 checkpoints](https://drive.google.com/drive/folders/1dbH6YJItD4GPdUncAigbXp1h1vrstjjy). They are visible to the project account; independent access has not been tested. The original prior `planseg_runpod.yaml` template, used as input to `build_config.py`, has not been located. The recorded generated configuration is available, but paths need adaptation. The SAM3 base weights are separately gated by their provider. Checkpoint and configuration discovery does not establish end-to-end reproducibility.

The repository includes the [original split manifest, selected configuration, and test results](../results/sam3_lora/), plus metrics for nine selected qualitative examples. These nine are not a ranking of all 400 test plans. Predictions for all 400 plans and for 7705 have not been located.

The recorded workflow requires Python, PyTorch with CUDA/BF16, SAM3 at the pinned commit, `opencv-python`, `numpy`, `Pillow`, `pycocotools`, `tqdm`, `PyYAML`, and `matplotlib`. Install SAM3 and its dependencies according to its upstream instructions. The notebook modifies an upstream SAM3 MLP implementation for LoRA backpropagation and includes a trainer compatibility patch. Review these changes and their associated upstream version before running. The source files were checked for Python syntax but the SAM3 pipeline was not rerun for this repository handoff. The final notebook gallery cell also uses an undefined `Q`; set it to the intended output directory before using that optional gallery cell.

## Data and evaluation policy

Images and masks use the repository data contract. The recorded SAM3 evaluator applies the text prompts `wall`, `door`, `window`, and `room`; it assigns each pixel to the highest-confidence mask or background below the selected threshold. Model and threshold selection use the 50 validation plans. These labels and fusion rules are part of the evaluation protocol. The full dataset was previously audited, so the test split is not a completely independent holdout.
