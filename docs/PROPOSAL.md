# ResPlan: CS5330 Capstone 提案草稿（中文）

**状态：**供团队审阅的工作草稿。数据集、最终项目范围和经教师批准的延期日期尚未最终确认。本文未报告任何实验结果。

## 项目说明

ResPlan 将研究住宅户型图的语义分割。当前拟识别墙体、门和窗。输入为户型图图像，预期输出为像素级分割掩码及可视化叠加图，用于展示各类元素的位置。

## 研究动机与问题

户型图包含细线、小型符号和多种绘图风格，因此从栅格图像中恢复元素边界可能较困难。本项目拟研究：

> 传统图像处理方法和现代分割模型识别户型图元素的效果如何？自适应分辨率策略能否改善分割质量与推理速度之间的权衡？

## 拟定方法

1. **数据与标签：**检查候选 CubiCasa5K 子集，核实图像与掩码是否对齐、标签定义、文件格式及许可条款，然后建立可复现的数据加载器，并固定训练、验证和测试集划分。
2. **传统基线：**实现一个简单且有文档说明的图像处理基线，作为比较参照。
3. **U-Net：**针对选定的户型图标签训练语义分割模型。
4. **SAM 对比：**若课程进度允许，使用有记录的点提示或框提示评估零样本 SAM。
5. **可选的自适应分辨率实验：**比较统一分辨率流程与一种在细节密集区域分配更高分辨率的策略。报告准确率和速度；即使没有提升，也如实报告结果。

## 评估计划

- 在留出的测试集上报告各类别的 Dice 和 IoU。
- 对自适应分辨率对比，在相同硬件和计时流程下报告推理速度（FPS）。
- 展示输入图像、参考掩码、预测结果及叠加图，并分析典型失败案例，例如细墙断裂或门窗符号漏检。
- 如果数据集条件允许，按建筑或原始户型图划分数据，以减少相似图纸视图之间的数据泄漏。

## 候选数据集与来源

CubiCasa5K 是当前候选数据集（[数据集记录](https://zenodo.org/records/2613548)）。现有项目来源清单记录其许可为 CC BY-NC-SA 4.0。提案素材包含数据集中的户型图样例，以及根据墙体、门和窗的多边形标注渲染的参考掩码。这些素材仅用于说明，不是模型预测结果。开展实验或重新分发前，应核实许可条款、标注约定和课程使用范围。数据集本身不会放入本仓库。

现有的 `ResPlan` 预览图是对矢量几何进行渲染后用于检查的图像，不是原始栅格户型图、经过验证的标注集，也不是模型输出。

## 项目范围边界

当前课程规模的目标是户型元素分割和可量化评估。房间功能推断、文字识别、完整建筑理解，以及法律或房产相关结论不在当前范围内。

## 待确认事项

- 确认数据集子集、许可，以及选定标注是否支持最终标签集合。
- 确认类别数量，以及门、窗和墙区域重叠时的处理方式。
- 确认训练、验证和测试集划分，以及现有硬件能够处理的数据量。
- 确认 SAM 和自适应分辨率是否都能纳入课程进度，或其中一项是否应作为可选内容。
- 记录教师批准的延期日期，并确认是否会改变各次 check-in 的安排。
- 团队登记表还提到了房间标签和自适应分辨率实验；请在最终提交前确认这些是否属于核心范围，并与本提案统一。

## English version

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

CubiCasa5K is the current dataset candidate ([dataset record](https://zenodo.org/records/2613548)). The existing project source manifest records a CC BY-NC-SA 4.0 license. The proposal assets include sample floor plans and a rendered reference mask from the dataset's wall, door, and window polygons. Those assets are illustrations, not model predictions. Verify the license terms, annotation conventions, and permitted course use before experiments or redistribution. The dataset itself is not included in this repository.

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

