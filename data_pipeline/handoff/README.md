# PlanSeg D4 Data Interface

This package supplies data only. It does not define a model, training loop, optimizer, or evaluation method. The standalone notebook `PlanSeg_D4_data_interface.ipynb` embeds a de-identified manifest and module and can run on CPU. It requires the prepared v2 images and class-index masks.

The default `audit391_dedup_source` policy keeps 3,838 training, 371 validation, and 373 test plans, for 4,582 total. The 352 computer-vision candidates and 62 OOF-guided label-review candidates overlap by 23 plans. After adding the earlier 28 training duplicates, 417 plans are excluded. The default policy also excludes plan 7705, whose source SVG was confirmed incomplete. The earlier 4,583-plan selection is available as `audit391_dedup`. Computer-vision candidates were excluded as a selection policy; not all are confirmed annotation errors.

D4 augmentation applies only to training data. Four right-angle rotations and optional reflection produce eight pixel-exact transforms. `d4_random` samples 3,838 views per epoch; `d4_enumerated` samples 30,704. These are transformed views, not independent new floor plans. This handoff does not include interpolated 30-degree transforms.

The default image output is B × 3 × 512 × 512 float32 RGB in 0..1; masks are B × 512 × 512 int64 with class IDs 0 background, 1 wall, 2 door, 3 window, and 4 room. `get_numpy()` supplies HWC uint8 RGB for classical methods or SAM. `legacy_uint8_hwc` supports the earlier U-Net's `to_input` function. Do not apply normalization twice.

The de-identified manifest retains public sample IDs, split and style, relative paths, image and mask SHA-256 hashes, selection policies, and controlled source codes. It excludes reviewer identities, free-text notes, local evidence paths, internal run IDs, and individual audit scores.

Source codes identify global edge screening, local grid screening, OOF-guided label review, duplicate screening, and source SVG confirmation. The original 400-plan test set remains available with `policy='original'`. The filtered 373-plan subset is not a new independent test set, and its score is not evidence of improvement over the original test set.
