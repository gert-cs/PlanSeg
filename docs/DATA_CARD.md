# Data Card: CubiCasa5K and the Prepared PlanSeg Data

## Source and access

The project uses [CubiCasa5K](https://zenodo.org/records/2613548), a dataset of 5,000 floor-plan images and polygon annotations. The upstream [dataset repository and license](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE) identify the dataset license as Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). Review the original terms before use or redistribution; this does not automatically determine the license of separately supplied models or code.

The [prepared 512-pixel images and masks](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv) are stored outside Git. The directory has link-viewing metadata, but independent reader access has not been verified. The [data interface](../data_pipeline/handoff/) and its de-identified selection manifest are in the repository. See [Reproducibility](REPRODUCIBILITY.md) for the required folder structure.

## Units, splits, and labels

Each record is a floor-plan image and its aligned class-index mask. The original partition has 4,200 training, 400 validation, and 400 test plans. The default audited policy keeps 3,838 / 371 / 373; it is a selection from the original data, not a new independent dataset. The original 400 test plans are used for the main reported model results. The SAM3 experiment uses an original-data subset of 500 training and 50 validation plans plus all 400 test plans; its [manifest](../results/sam3_lora/splits.json) records their IDs.

| ID | Class | Label-spec mapping |
|---:|---|---|
| 0 | Background | Pixels not covered by the mapped foreground layers |
| 1 | Wall | Wall, external wall, column, and railing polygons |
| 2 | Door | Door openings except `Door None` |
| 3 | Window | Window polygons |
| 4 | Room | Space polygons, including outdoor spaces, and `Door None` openings |

The project-specific [label generator](../scripts/planseg_labels.py) paints regions, structural elements, and then openings in that order, so later layers overwrite earlier ones. In particular, the room ID includes `Space Outdoor`; it must not be interpreted as exclusively indoor space. Source annotations and category choices are documented in the [label mapping](label_spec_v2_category_map.json).

## Preparation and selection

Images are resized while preserving aspect ratio to a 512-pixel long edge, then padded on the right and bottom to 512 × 512. Masks share the transformed geometry and use class indices, not visualization colors. The U-Net interface returns RGB values in 0–1 and normalizes exactly once inside the model pipeline. Paired D4 transforms are available for training; the reported U-Net D run uses no geometric augmentation.

The audited policy excludes selected audit candidates and duplicate training plans; exclusion does not prove every candidate is mislabeled. The de-identified manifest preserves sample IDs, selection flags and image/mask checksums, without reviewer identities or free-text comments. The selection uses data-quality inspection across all 5,000 plans, including validation and test, so those sets are not completely independent of prior project analysis. See the [interface documentation](../data_pipeline/handoff/README.md) and [training settings](../README.md#methods).

## Quality and limitations

Source SVG for `high_quality_architectural_7705` contains only seven wall polygons and no door, window, or room annotations. It remains in the original 400-plan test set and is excluded by the default audited policy. The wall-edge screening did not detect its missing categories. Other partial annotation omissions, drawing-scope ambiguities, and model errors may exist; their frequency is unknown.

Across the 400 prepared test masks, two have no room pixels, three have no door pixels, two have no window pixels, and none have zero wall pixels. Zero pixels do not by themselves establish an annotation defect, and these counts do not detect partial omissions. Dense drawings, projection lines, multiple views, and exterior boundaries are possible sources of ambiguity, but their causal impact has not been established. See the [case discussion](../README.md#discussion) and [7705 sensitivity analysis](../README.md#appendix-7705-sensitivity-analysis).
