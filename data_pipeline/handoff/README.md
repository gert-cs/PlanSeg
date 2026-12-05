# PlanSeg D4数据接口交接版

本包只提供数据，不定义模型、训练循环、优化器或评测模型。主入口 `PlanSeg_D4_data_interface.ipynb` 内嵌去敏JSON与模块，CPU Colab即可运行。旧notebook和原始审计文件保留。

默认数据目录模板：`/content/drive/MyDrive/PlanSeg/data/cubicasa5k_512_v2`。需已生成的v2图像和类别索引mask。公开样本编号与相对路径必须保留，接口才能找到数据。

默认 `audit391_dedup_source` 保留train3838/val371/test373，共4582。CV352与OOF引导复核62重合23；并入旧28训练重复图后排除417，再补排源SVG已确认缺失的7705，共排除418。此前4583张口径可选 `audit391_dedup`。CV候选被整体排除是选定的数据策略，不是全部已确诊标错。

No.1增强仅对train执行。四个直角旋转×可选镜像，共8种像素精确变换。默认 `d4_random` 每epoch3838次取样；`d4_enumerated` 每epoch30704次取样。这是变换视图，不是独立新图纸。此共享版未提供30°/60°插值变换。

默认图像：B×3×512×512、float32、RGB、0..1；mask：B×512×512、int64、0背景/1墙/2门/3窗/4房间。`get_numpy()` 提供HWC uint8 RGB，供经典方法/SAM读取。`legacy_uint8_hwc` 兼容旧U-Net的to_input；不能重复归一化。

去敏JSON只保留公开图纸ID、split/style、相对数据路径、图与mask SHA256、排除策略与受控来源代码。已删除审查人、全部自由文本备注、证据本机路径、内部运行ID、逐图CV/OOF评分和私有文件引用。详细审计原件不在交接包内。

来源代码：`cv_global_edges`全图CV；`cv_grid_zero`局部网格；`oof_guided_label_review`OOF引导的标注复核；`duplicate_screen`重复图；`source_svg_check`源SVG确认。原始test400仍可通过 `policy='original'` 读取；筛后test373不等于新的独立测试集，不能把筛图当成模型提升。
