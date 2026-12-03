# MLU590 主实验记录

本文记录寒武纪 MLU590-M9D 上的 UP 主实验。官方精度、NVIDIA 精度和作者源码复跑数据沿用项目提供的 NVIDIA / C500《主实验复现指南》。同一训练任务可能使用不同配方，实际配方见表中对应平台一列。

| 模型（官方源码） · 训练 YAML | 数据集 / 指标 | NVIDIA 训练配置 | MLU590 实际训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [参考 YAML](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 4×256 · 100 轮，AMP，Nesterov SGD，LR 0.4 · [实际 YAML](../../outputs/resnet50-mlu590/full.yaml) | 75.5% | 75.448%（A800） | 76.850%（第 100 轮） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [参考 YAML](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 · [实际 YAML](../../outputs/yolox-s-megvii-mlu590/full/yolox-s.yaml) | 40.5 AP | 39.336 AP（A800） | 39.308 AP（第 290 轮，−0.070%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [参考 YAML](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 |  | 47.8 AP | 47.310 AP（A100） |  | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [参考 YAML](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1（训练中） · [实际 YAML](../../outputs/yolo26s-classify-mlu590-20261203_110516/yolo26s_classify.yaml) | 76.0% | 75.232%（A100） |  | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [参考 YAML](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） · [实际 YAML](../../outputs/detr-r50-mlu590/full/detr-r50.yaml) | 39.5 AP | 39.514 AP（A800） | 39.188 AP（第 134 轮，−0.824%） | 39.819 AP |

MLU590 主表取训练期间最佳验证成绩。检测的相对精度差按 (MLU590 − NVIDIA) / NVIDIA × 100% 计算。ResNet-50 的 MLU590 运行与 NVIDIA 的 FAIR 参考配方在 batch、轮数、精度和学习率上均有差异，因此不计算相对精度差。YOLO26s 分类正在训练，检测仅有单卡 AMP 验证，最终精度留空。

### 最佳检查点独立复测

| 任务 | MLU590 训练期最佳 | MLU590 独立全量复测 | MLU590 记录 |
| --- | ---: | ---: | --- |
| ResNet-50 | 76.850% Top-1 | 76.812% Top-1（FP32 复测） | [训练日志](../../outputs/resnet50-mlu590/full/console.log) · [复测日志](../../outputs/resnet50-mlu590/eval-best-fp32-Hq8XWIvD/console.log) |
| YOLOX-S | 39.308 AP | 39.304 AP | [训练指标](../../outputs/yolox-s-megvii-mlu590/full/outputs/results/metrics.json) · [复测日志](../../outputs/best-checkpoint-retest-20261202_171217.oW5QfG/yolox-s/evaluate.log) |
| DETR R50 | 39.188 AP | 39.188 AP | [训练日志](../../outputs/detr-r50-mlu590/full/console.log) · [复测日志](../../outputs/best-checkpoint-retest-20261202_171217.oW5QfG/detr-r50-retry/evaluate.log) |

参考记录中的 YOLOX-S 最佳检查点独立复测为 A800 39.331 AP。

## 训练效率

### 表 1　原始实验记录（加速卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。表内 batch、精度和步数对应原 NVIDIA 参考实验。MLU590 当前记录缺少同口径的逐卡计算时间，MLU590 列留空。训练日志中的 batch time 包含流水线开销。

| 任务 | 数据集 / 输入 | 参考每卡 batch / 精度 | 参考步/卡/轮 | UP · NVIDIA | UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6（A800） |  | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3（A800） |  | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9（A100） |  | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9（A100） |  | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3（A800） |  | 3,307.2（A800） |

### 表 2　单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | MLU590-M9D |
| --- | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 |  |
| FP32 矢量 | 19.5 | 19.5 |  |
| FP16 矩阵（稠密） | 312 | 312 |  |
| BF16 矩阵（稠密） | 312 | 312 |  |
| TF32 矩阵（稠密） | 156 | 156 |  |
| FP16 通用算术 | 78 | — |  |
| BF16 通用算术 | 39 | — |  |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 |  |

服务器识别的板卡为 MLU590-M9D，单卡显存 80 GiB。表内 MLU590 分项峰值待取得该板型可按上述计算口径对照的规格后填写。[寒武纪思元 590 产品发布](https://www.cambricon.com/index.php?a=show&c=index&catid=127&id=51&m=content)

### 表 3　MLU590 相对 NVIDIA 的训练效率（各任务 NVIDIA 基线 = 100%）

| 任务 | NVIDIA 基线 | 参考训练精度 | 速度比 MLU590 / NVIDIA | 按 FP32 矩阵 | 按 FP32 矢量 | 按 FP16 矩阵 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | A800 | FP32 |  |  |  |  |
| YOLOX-S | A800 | AMP |  |  |  |  |
| YOLO26s 检测 | A100 | AMP |  |  |  |  |
| YOLO26s 分类 | A100 | AMP |  |  |  |  |
| DETR R50 | A800 | FP32 |  |  |  |  |

速度比按同一任务的 NVIDIA 卡秒 ÷ MLU590 卡秒计算。相对效率为速度比 ÷（MLU590 峰值 ÷ NVIDIA 同口径峰值）× 100%。两项输入数据均核实后再填表。

## 1. 下载仓库，启动容器
