# RSNA 2025 Intracranial Aneurysm Detection — 技术报告与开源代码

> 本仓库整理并开源了 Kaggle 医学影像竞赛 **[RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection)** 的完整推理迭代 Notebook（4 个版本）与技术复盘，涵盖多模态 3D DICOM 预处理、32 通道 2.5D `EfficientNetV2-S` 5-Fold 集成基线、线上提交成绩演进以及向金牌方案进阶的完整路线图。

---

## 一、Kaggle 线上提交成绩与迭代总览

![Kaggle Submissions](assets/kaggle_submissions.jpg)

| 迭代阶段 | 提交名称 / 对应 Notebook | 状态 | Private LB | Public LB | 推理耗时 (UTC 执行时间) | 迭代说明 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **v0** | `RSNA-IAD \| Ensemble - 01`<br>(`rsna-iad-ensemble.ipynb`) | Succeeded | `0.69191` | `0.70624` | 235.51 s<br>(2025-10-13 06:48) | 初始 T4 GPU 集成框架，调用 `getre_r01.py` |
| **v0.5** | `RSNA-IAD \| Ensemble - 02` | Notebook Timeout | — | — | Timeout | 集成规模过大触发 Kaggle 推理限时 |
| **v1 (最佳 Private)** | `RSNA2025 32ch img infer [LB 0.69] share d05c77 - 10 / 11`<br>(`rsna2025-32ch-img-infer-lb-0-69-share-d05c77.ipynb`) | Succeeded | **`0.69542`** | `0.70866` | 153.09 s<br>(2025-10-14 03:36) | 切换精简 32ch 5-Fold 流水线与 `getre10.py`，耗时降 35%，Private LB 达最高点 |
| **v2** | `RSNA2025 32ch img infer [LB 0.69] share d05c77 - 20`<br>(`rsna2025-32ch-img-infer-lb-0-69-share-d05c77-2.ipynb`) | Succeeded *(after deadline)* | `0.69116` | `0.71052` | 142.80 s<br>(2025-10-14 19:28) | 升级依赖/权重包至 `pytorchlib1` + `getre20.py`，Public LB 突破 `0.710` |
| **v3 (最佳 Public)** | `RSNA2025 32ch img infer [LB 0.69] share d05c77 - 21`<br>(`rsna2025-32ch-img-infer-lb-0-69-share-d05c77-3.ipynb`) | Succeeded *(after deadline)* | `0.69313` | **`0.71161`** | 180.34 s<br>(2025-10-14 19:29) | 升级推理融合脚本至 `getre21.py`，Public LB 进一步提升至 `0.71161` |

> **LB 复盘洞察**：从 v0 到 v3，Public LB 呈现单调上升趋势（`0.70624 → 0.70866 → 0.71052 → 0.71161`），而 Private LB 在 v1（`0.69542`）达到峰值，说明后续面向 Public LB 的进一步调参/融合存在轻微过拟合，且 `Ensemble - 02` 的超时教训也印证了在 Kaggle 离线沙箱中控制推理时延的重要性。

---

## 二、赛题背景与核心技术难点

### 2.1 数据集与多模态挑战（RSNA-ICA）
本赛题由北美放射学会（RSNA）联合 ASNR、SNIS、ESNR 主办，包含来自全球多家医疗机构超过 **7,200 个神经血管影像序列**，覆盖四种模态：
- **CTA**（CT 血管造影）
- **MRA**（磁共振血管造影）
- **T1 post-contrast MRI** & **T2-weighted MRI**

### 2.2 14 维标签与加权多标签 AUC 指标
每个 `SeriesInstanceUID` 需预测 **14 个二分类概率**（1 个全局 `Aneurysm Present` + 13 个颅内具体血管解剖部位）。官方评测指标为加权多标签 ROC-AUC：

$$\text{Score} = \frac{1}{2} \left( \text{AUC}_{\text{Aneurysm Present}} + \frac{1}{13} \sum_{i=1}^{13} \text{AUC}_{\text{location}_i} \right)$$

其中 `Aneurysm Present` 权重为 **13**（独占总分 **50%**），其余 13 个解剖位置各占权重 **1**。

---

## 三、核心架构：32-Channel 2.5D EfficientNetV2-S 推理引擎

```mermaid
flowchart TD
    A["Kaggle RSNA Inference Server\n逐序列传入 series_path"] --> B["DICOMPreprocessorKaggle\n自动识别 单文件3D / 多文件2D"]
    B --> C["Z轴空间排序\nImagePositionPatient[2] → 回退 InstanceNumber"]
    C --> D["分模态强度归一化\nCT: [0,500] 映射 / MR: p1–p99 分位数归一化"]
    D --> E["3D 体素重采样\nscipy.ndimage.zoom → 统一 (32, 384, 384) uint8"]
    E --> F["维度转置与标准化\n(D,H,W) → (H,W,D) → Albumentations Normalize → (1,32,384,384)"]
    F --> G["5-Fold EfficientNetV2-S 集成\ntimm in_chans=32, AMP FP16, 禁用破坏性水平翻转 TTA"]
    G --> H["Sigmoid 概率 + 5-Fold 加权平均"]
    H --> I["Polars DataFrame (14列)\nfinally 块清理 /kaggle/shared 与 CUDA Cache"]
```

### 关键工程设计亮点
1. **2.5D 伪 3D 建模**：将全脑 3D 体积沿 Z 轴重采样至固定 32 层，直接作为 `tf_efficientnetv2_s.in21k_ft_in1k`（`in_chans=32`）的输入通道，兼顾 3D 上下文、低显存与 ImageNet-21k 预训练红利。
2. **双路径 DICOM 解析**：自动兼容“多张 2D DICOM 切片”与“单个多帧 3D DICOM 文件”，按 `ImagePositionPatient[2]` 物理坐标排序。
3. **解剖学左右对称约束**：13 个定位标签中包含 **5 对严格区分 Left / Right 的对称血管**，常规水平翻转 TTA 会导致左右标签错位，因此默认 `use_tta = False`。
4. **防崩溃与防爆盘机制**：异常时返回保守概率 `[0.1] * 14`；`finally` 块自动清空并重建 `/kaggle/shared`、释放 CUDA 显存与 GC，防止长序列提交爆盘或 OOM。

---

## 四、开箱即用说明（Quickstart）

### 4.1 仓库文件说明
```text
.
├── README.md                                          # 项目技术报告与使用说明
├── assets/
│   └── kaggle_submissions.jpg                         # Kaggle 线上提交分数截图
├── rsna-iad-ensemble.ipynb                            # v0: 初始集成版 (Private 0.69191 / Public 0.70624)
├── rsna2025-32ch-img-infer-lb-0-69-share-d05c77.ipynb   # v1: 32ch 基线版 (Private 0.69542 / Public 0.70866)
├── rsna2025-32ch-img-infer-lb-0-69-share-d05c77-2.ipynb # v2: 依赖与脚本更新 (Private 0.69116 / Public 0.71052)
└── rsna2025-32ch-img-infer-lb-0-69-share-d05c77-3.ipynb # v3: 推理融合迭代 (Private 0.69313 / Public 0.71161)
```

### 4.2 环境依赖
```bash
pip install torch torchvision timm pydicom opencv-python-headless scipy albumentations polars pandas numpy
```

### 4.3 权重目录与独立运行启动代码
将 5 折权重放置于 `CFG.model_dir`（默认 `/kaggle/input/rsna2025-effnetv2-32ch`）：
```text
tf_efficientnetv2_s.in21k_ft_in1k_fold{0..4}_best.pth
```

如需在不依赖私有 tar 包（`pytorchlib*` / `sometimesp*`）的情况下直接运行可见的 32 通道 5-Fold 推理流水线，请移除 Cell 1 末尾的 `!tar` 与 `!python /tmp/getre*.py` 行，并在末尾追加官方推理服务启动入口：

```python
import os
import kaggle_evaluation.rsna_inference_server

load_models()
inference_server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(predict)

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway()
```

> **预处理分布对齐提醒**：若直接加载原公开权重 `rsna2025-effnetv2-32ch`，请保持 `DICOMPreprocessorKaggle` 中原有的 `slope=1, intercept=0` 与 CT `[0, 500]` 映射逻辑不变；若从零重新训练，建议恢复标准 HU 值重标定与多窗宽（CTA 血管窗 `WL=50/WW=350` + 脑窗 `WL=40/WW=80`）。

---

## 五、进阶提分方向（迈向金牌 Top 方案）

1. **两阶段 ROI 定位裁剪**：先用 3D U-Net / MedNeXt 分割脑区或 Willis 环血管，裁剪出高信噪比包围盒后再送入高分辨率分类网络。
2. **解剖学感知的左右交换 TTA**：水平翻转推理后，将预测向量中的 5 对左右对称标签索引 `[(0,1), (2,3), (4,5), (7,8), (9,10)]` 互换后再取平均，零训练成本解锁 TTA。
3. **跨架构异构集成**：融合 2.5D CNN（`EfficientNetV2` / `ConvNeXt`）、2.5D CNN + BiGRU/Transformer 以及纯 3D 骨干网络（3D ResNet / SwinUNETR）。
4. **指标对齐 Loss 与层级后处理**：按 `13:1` 对齐全局与局部 Loss 权重，并利用 13 个局部最大概率与 `Aneurysm Present` 的逻辑一致性做 OOF Stacking 校准。

---

> **免责声明**：本仓库代码与技术分析仅用于 Kaggle 竞赛与学术研究交流，不可直接用于临床诊断。
