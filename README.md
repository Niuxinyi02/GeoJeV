# GeoJeV: Unified Spatial Probability for Training-Free Efficient Evidence Acquisition in Ultra-High-Resolution Remote Sensing

<div align="right">
  <a href="#english">English</a> | <a href="#chinese">中文</a>
</div>

---

<a name="english"></a>
## English

[[arXiv]](https://arxiv.org/abs/2611.08879)

This repository provides the official implementation of **GeoJeV**. It is a training-free framework for evidence acquisition on ultra-high-resolution remote sensing images: a frozen JeV decision model produces a spatial probability distribution in one forward pass, which decides where to search (**Region Rank**), how many regions to keep (**Sparse Branch**) and when to stop (**Depth Gate**); a frozen MLLM then answers the question from the selected evidence.

> Ultra-high-resolution (UHR) remote sensing imagery provides rich spatial details but poses challenges for efficient understanding. Existing methods typically rely on generative multimodal large language models (MLLMs) for evidence acquisition. Reinforcement learning from human feedback (RLHF) rewards preferred responses rather than explicitly optimizing region-level relevance judgments, while repeated autoregressive decoding introduces additional computational overhead. To address these limitations, we propose GeoJeV, a training-free framework that formulates evidence acquisition as spatial probability-driven decision making. At each evaluated region, a frozen JeV model produces a probability distribution over candidate regions. Specifically, Region Rank prioritizes the candidates, Sparse Branch adaptively sets the branching width through sparse probability support, and Depth Gate controls refinement depth through branch sparsity and distribution concentration. By coordinating search priority, branching width, and refinement depth through a shared distribution, GeoJeV reduces reliance on RLHF-aligned generation and eliminates intermediate decoding. Experiments on LRS-GRO, MME-RealWorld-RS, and LRS-VQA achieve accuracies of 60.59%, 52.79%, and 34.32%, respectively. Across the three benchmarks, GeoJeV improves the average accuracy of Qwen3-VL-8B by +5.32 pp with only 1.12 additional seconds per question, while achieving a 7.8× inference speedup over the recent method.

Figure 1 illustrates the motivation and the overall performance.

<p align="center">
  <img src="./assets/geojev_fig1.png" alt="Motivation and performance of GeoJeV" width="95%">
</p>

Fig. 2 gives an overview of GeoJeV.

<p align="center">
  <img src="./assets/geojev_overview.png" alt="Overview of GeoJeV" width="95%">
</p>

### Highlights

- **Training-free search control:** a frozen JeV decision model replaces generative search instructions; no component is trained and no intermediate autoregressive decoding is needed.
- **One distribution, three decisions:** each JeV forward pass yields a probability distribution over a 3×3 grid that is shared by Region Rank (search priority), Sparse Branch (branching width) and Depth Gate (refinement depth).
- **Support-based branching:** sparsemax of the log-probabilities gives the number of open branches, so comparable scores open several branches and clear score gaps open few, without a threshold to tune.
- **Geometry-based early stopping:** Depth Gate stops a region without a forward pass when its sibling group kept a single region and its distribution is closer to the one-hot vector than to the uniform one.
- **Accuracy–latency trade-off:** +5.32 pp average accuracy of Qwen3-VL-8B with 1.12 additional seconds per question, and a 7.8× speedup over ZoomSearch; the gains transfer to LLaVA-OV-7B (+14.29 pp).

### Main Results

Accuracy (%) and latency (s/Q) reported in **Table III of the paper**:

| Method | LRS-GRO | MME-RealWorld-RS | LRS-VQA | Avg. Acc. | Avg. Lat. |
|---|---:|---:|---:|---:|---:|
| Direct | 57.68 | 41.94 | 32.11 | 43.91 | 10.47 |
| ZoomSearch | 55.32 | 38.17 | 32.62 | 42.04 | 90.06 |
| WeaveEarth | 59.86 | 47.21 | 31.02 | 46.03 | **10.09** |
| GeoJeV | **60.59** | **52.79** | **34.32** | **49.23** | 11.59 |

---

<a name="chinese"></a>
## 中文

[[arXiv]](https://arxiv.org/abs/2611.08879)

本仓库提供 **GeoJeV** 的官方实现。GeoJeV 是一种面向超高分辨率遥感图像的免训练证据获取框架：冻结的 JeV 决策模型通过一次前向传播产生空间概率分布，据此决定搜索位置（**Region Rank**）、保留区域数量（**Sparse Branch**）与停止时机（**Depth Gate**）；随后由冻结的多模态大模型基于所选证据作答。

> 超高分辨率（UHR）遥感图像空间细节丰富，但给高效理解带来挑战。现有方法通常依赖生成式多模态大语言模型（MLLM）完成证据获取。基于人类反馈的强化学习（RLHF）奖励的是更受偏好的回答，而非显式优化区域级相关性判断；同时，反复的自回归解码带来额外的计算开销。为此，我们提出 GeoJeV，一种免训练框架，将证据获取表述为空间概率驱动的决策过程。在每个被评估的区域，冻结的 JeV 模型产生候选区域上的概率分布。具体而言，Region Rank 对候选区域排序，Sparse Branch 通过稀疏概率支撑自适应设定分支宽度，Depth Gate 通过分支稀疏性与分布集中度控制细化深度。通过共享的概率分布协调搜索优先级、分支宽度和细化深度，GeoJeV 降低了对 RLHF 对齐生成的依赖，并消除了中间解码。在 LRS-GRO、MME-RealWorld-RS 和 LRS-VQA 上的准确率分别为 60.59%、52.79% 和 34.32%。在三个基准上，GeoJeV 以每题仅增加 1.12 秒的代价将 Qwen3-VL-8B 的平均准确率提升 +5.32 个百分点，同时相较近期方法实现 7.8 倍推理加速。

图 1 展示了 GeoJeV 的研究动机与整体性能。

<p align="center">
  <img src="./assets/geojev_fig1.png" alt="GeoJeV 的研究动机与整体性能" width="95%">
</p>

图 2 为 GeoJeV 的方法总览。

<p align="center">
  <img src="./assets/geojev_overview.png" alt="GeoJeV 方法总览" width="95%">
</p>

### 方法特点

- **免训练的搜索控制：** 用冻结的 JeV 决策模型取代生成式搜索指令，不训练任何组件，也不需要中间自回归解码。
- **一个分布，三项决策：** 每次 JeV 前向传播给出 3×3 网格上的概率分布，Region Rank（搜索优先级）、Sparse Branch（分支宽度）和 Depth Gate（细化深度）共用这一分布。
- **基于支撑集的分支：** 对对数概率做 sparsemax，以正支撑集的大小作为开放分支数；分数相近时多开分支，分数差距明显时少开，无需调节阈值。
- **基于几何分布的早停：** 当同组候选只保留一个区域、且其分布更接近独热向量而非均匀分布时，Depth Gate 让该区域不做前向传播即停止。
- **精度与时延的权衡：** Qwen3-VL-8B 的平均准确率提升 +5.32 个百分点，每题仅增加 1.12 秒，相较 ZoomSearch 加速 7.8 倍；增益可迁移到 LLaVA-OV-7B（+14.29 个百分点）。

### 主要结果

以下为论文 **Table III** 报告的准确率（%）与时延（秒/题）：

| 方法 | LRS-GRO | MME-RealWorld-RS | LRS-VQA | 平均准确率 | 平均时延 |
|---|---:|---:|---:|---:|---:|
| Direct | 57.68 | 41.94 | 32.11 | 43.91 | 10.47 |
| ZoomSearch | 55.32 | 38.17 | 32.62 | 42.04 | 90.06 |
| WeaveEarth | 59.86 | 47.21 | 31.02 | 46.03 | **10.09** |
| GeoJeV | **60.59** | **52.79** | **34.32** | **49.23** | 11.59 |

---

## Repository Layout / 代码结构

```text
GeoJeV/
├── assets/                          # Figures
├── data/
│   └── build_manifests.py           # Manifest builder
├── geojev/                          # Core package
│   ├── jev_schema.py                # JeV prompts
│   ├── jev_preprocessor_config.json # JeV preprocessing
│   └── backbones/                   # Answerers
├── tests/                           # Unit tests
├── run_geojev.py                    # Benchmark inference
├── demo.py                          # Single-image demo
├── evaluate.py                      # Scoring
├── requirements.txt
└── LICENSE                          # Apache-2.0
```

## Platform / 运行环境

The paper's results were obtained with Python 3.12, PyTorch 2.12.1 and CUDA 13.0 on an NVIDIA GeForce RTX 5090.

论文结果在 Python 3.12、PyTorch 2.12.1、CUDA 13.0 和 NVIDIA GeForce RTX 5090 上获得。

## License / 许可证

Apache-2.0; see `LICENSE`. GeoJeV follows the hierarchical zoom-search pipeline of [ZoomSearch](https://github.com/kiki-zyq/ZoomSearch) (Zhou et al., arXiv 2511.20460); the code here is an independent implementation of the method described in the GeoJeV paper and contains no code from the ZoomSearch repository. The decision-prompt helpers in `geojev/jev_schema.py` come from [metask-ai/metask-jev](https://github.com/metask-ai/metask-jev) (Apache-2.0). We thank the authors of JeV, Qwen3-VL, LLaVA-OneVision, MME-RealWorld-RS, LRS-VQA and LRS-GRO for releasing their models and benchmarks.

本仓库采用 Apache-2.0 许可，详见 `LICENSE`。

## Citation / 引用

If you find this work useful, please cite:

```bibtex
@misc{niu2026geojev,
  author  = {Niu, Xinyi and Chen, Lingfeng and Zhang, Jiehua and Hu, Panhe and Liu, Li and Liu, Zhen and Liu, Yongxiang},
  title   = {GeoJeV: Unified Spatial Probability for Training-Free Efficient Evidence Acquisition in Ultra-High-Resolution Remote Sensing},
  year    = {2026},
  eprint  = {2611.08879},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url     = {https://arxiv.org/abs/2611.08879}
}
```

## Contact / 联系方式

**Xinyi Niu**

National University of Defense Technology / 国防科技大学

[niuxinyi23@nudt.edu.cn](mailto:niuxinyi23@nudt.edu.cn)

**Lingfeng Chen**

National University of Defense Technology / 国防科技大学

[chenlingfeng@nudt.edu.cn](mailto:chenlingfeng@nudt.edu.cn)
