# ResPlan: CS5330 Capstone Proposal Draft

**Status:** Working draft for team review. The dataset, final scope, and approved extension dates are not yet confirmed. No experimental results are reported here.

## Project description

ResPlan will investigate semantic segmentation of residential floor plans. The working label set is walls, doors, and windows. Given a floor-plan image, the intended output is a pixel-level mask and a qualitative overlay that shows where each element is located.

## Motivation and question

Floor plans contain thin lines, small symbols, and variable drawing styles. These details can make element boundaries difficult to recover from a raster image. This project asks:

> How well can classical image-processing methods and modern segmentation models identify floor-plan elements, and can an adaptive-resolution strategy improve the trade-off between segmentation quality and inference speed?

## Planned approach

1. **Data and labels:** Inspect a candidate CubiCasa5K subset, verify image-mask alignment, label definitions, file formats, and license terms, then build a reproducible data loader and fixed train/validation/test split.
2. **Classical baseline:** Implement a simple, documented image-processing baseline as a reference point.
3. **U-Net:** Train a semantic segmentation model on the selected floor-plan labels.
4. **SAM comparison:** Evaluate zero-shot SAM with documented point or box prompts, if this remains feasible within the course scope.
5. **Optional adaptive-resolution study:** Compare a uniform-resolution pipeline with a strategy that allocates finer resolution to detail-dense regions. Report both accuracy and speed, including negative results if there is no improvement.

## Evaluation plan

- Report class-wise Dice and IoU on a held-out split.
- Report inference speed (FPS) for the adaptive-resolution comparison, using the same hardware and timing procedure.
- Include image, reference mask, prediction, and overlay panels, plus representative failure cases such as broken thin walls or missed door/window symbols.
- Prefer splits by building or source plan when the dataset permits, to reduce leakage between similar views of the same plan.

## Candidate data and provenance

CubiCasa5K is the current dataset candidate ([dataset record](https://zenodo.org/records/2613548)). The upstream [dataset license](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE) identifies CC BY-NC 4.0; an earlier version of this proposal incorrectly included SA. The proposal assets include sample floor plans and a rendered reference mask from the dataset's wall, door, and window polygons. Those assets are illustrations, not model predictions. Verify the license terms, annotation conventions, and permitted course use before experiments or redistribution. The dataset itself is not included in this repository.

The existing `ResPlan` preview is a rendering of vector geometry for inspection. It is not an original raster plan, a validated annotation set, or a model output.

## Scope boundaries

The current course-sized goal is element segmentation and measurable evaluation. Room-function inference, text recognition, full building understanding, and legal or property conclusions are outside the current scope.

## Open decisions

- Confirm the dataset subset, license, and whether the selected annotations support the final label set.
- Confirm the number of classes and how overlapping door/window/wall regions are handled.
- Confirm the train/validation/test split and the amount of data that can be processed on available hardware.
- Confirm whether SAM and adaptive resolution both fit the course schedule, or whether one should be treated as optional.
- Record the instructor-approved extension dates and whether they change any check-in requirements.
- The team registration sheet also mentions room labels and an adaptive-resolution experiment. Confirm whether these are core requirements and align this proposal before final submission.

