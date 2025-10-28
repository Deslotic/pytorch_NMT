# PyTorch-NMT: 端到端中英翻译系统与SOTA推理优化

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch Version](https://img.shields.io/badge/PyTorch-1.10%2B-orange.svg)](https://pytorch.org/)

## 项目简介

本项目是使用 PyTorch 实现的一个完整的中英神经机器翻译 (NMT) 系统，基于经典的 Transformer 架构。与侧重于从零构建底层框架的 [NumpyAD-Transformer](https://github.com/Deslotic/numpy_AD_transformer) 项目不同，本项目专注于**运用行业标准工具（PyTorch）进行工程实践**，并深入研究和实现了**现代 Transformer 的关键优化技术**，特别是针对**推理性能的 KV Cache 机制**。项目旨在展示构建、训练、评估和优化端到端 AI 应用的能力。

**请注意：** 本项目主体工作于 **2025年9月** 前后完成，近期整理后将最终版本上传至 GitHub，因此仓库提交历史可能无法完全反映开发过程。

## ✨ 核心特性与亮点

* **标准 Transformer 实现:**
    * 基于 PyTorch 构建了标准的 Encoder-Decoder Transformer 模型。
* **完整的 NMT 工作流:**
    * 实现了从数据处理到模型评估的全流程：
        * 中英文分词器（Jieba & Regex）。
        * 动态词表构建（含 `<pad>`, `<unk>`, `<sos>`, `<eos>`）。
        * 自定义 `Dataset` 与 `DataLoader`（含 `collate_fn` 实现 padding 和移位）。
        * 封装的 `Translator` 类，集成训练、推理和评估逻辑。
        * 使用 SacreBLEU 进行标准化评估。
* **现代 Transformer 优化技术:**
    * **手写 KV Cache:** 在 MultiHeadAttention 模块中**从零实现了 KV Cache 机制**，显著优化自回归解码效率，将复杂度从 O(N²) 降至 O(N)。
    * **Pre-LN 架构:** 采用 Layer Normalization 放置于子层（Self-Attention, FFN）开头的设计，进一步缓解梯度消失。 
    * **Weight Tying:** 实现了 Decoder Embedding 层和最终输出层（Generator）的权重绑定，有效压缩模型参数。
    * **现代组件:** 使用 GELU 激活函数。
* **先进的训练策略:**
    * 优化器选用 **AdamW**。
    * 应用**梯度裁剪 (Gradient Clipping)** 防止梯度爆炸。
    * 采用 **Warmup + Cosine Annealing 学习率调度器**。
    * 使用**标签平滑 (Label Smoothing)** 提升模型泛化能力。

## 📚 项目结构

```
PyTorch-NMT/
├── cfg.py               # -> 配置文件 (路径, 超参数, 模型参数)
├── utils                # -> 中英文分词器实现
│   ├── __init__.py
│   ├── loader.py        # -> 自定义 Dataset 与 DataLoader, collate_fn
│   ├── tokenizer.py     # -> 中英文分词器实现
│   └── vocab.py         # -> 词表构建工具
│
├── transformer.py       # -> Transformer 模型核心架构 (含 KV Cache, Post-LN, Weight Tying)
├── translator.py        # -> 封装训练、推理、评估逻辑的主类
├── test.py              # -> 用于测试翻译效果的脚本
├── data/                # -> 数据与词表存放目录
│   ├── train.json
│   ├── val.json
│   ├── en_id2vocab.json
│   └── ...
│
├── models/              # -> 模型权重保存目录
│   ├── best.pt
│   └── last.pt
│ 
├── docs/                # -> 详细技术文档
│   └── technical_details.md
│
└── README.md            # -> 本文件

```

## ▶️ 使用示例

1.  **配置环境:** 安装 PyTorch 及相关依赖 (`jieba`, `sacrebleu`, `tqdm`)。
2.  **准备数据:** 将训练数据 (`train.json`) 和验证数据 (`val.json`) 放置在 `data/` 目录下（格式为 `[[英文句子1, 中文句子1], [英文句子2, 中文句子2], ...]`）。词表文件会自动生成。
3.  **修改配置:** 根据需要调整 `cfg.py` 文件中的路径、超参数和模型参数。
4.  **开始训练:**
    ```bash
    python translator.py
    ```
    训练脚本会自动加载数据、构建词表、训练模型，并在验证集上评估 BLEU 分数，保存最优模型。
5.  **进行翻译:**
    ```python
    from translator import Translator

    translator = Translator() # 会自动加载最优模型 (best.pt)
    sentences = ["Hello world.", "How are you?"]
    translations = translator.translate(sentences, kv_cache=True) # 使用 KV Cache 加速
    for en, zh in zip(sentences, translations):
        print(f"EN: {en}")
        print(f"ZH: {zh}")
    ```

## 🛠️ 技术深度解析

关于数据处理流程、模型架构细节、KV Cache 实现原理、训练策略等**详细内容**，请参阅完整的技术文档：

**➡️ [详细技术文档 (Technical Details)](./docs/technical_details.md)**