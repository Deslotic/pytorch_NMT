# PyTorch-NMT 技术文档

本文档详细解析了 PyTorch-NMT 项目的技术细节，包括数据处理流程、Transformer 模型架构及其优化、训练和推理策略。

## 1. 端到端工作流

本项目构建了一个完整的中英神经机器翻译 (NMT) 工作流，涵盖了从原始文本到翻译结果的各个环节。

### 1.1 配置管理 (`cfg.py`)

为了方便管理和调整，项目的所有配置项，包括文件路径、训练超参数（学习率、批大小、周期数等）和模型参数（维度、头数、层数等），都集中定义在 `cfg.py` 文件中。

### 1.2 分词 (`tokenizer.py`)

针对中英文的不同特性，采用了不同的分词策略：
- 英文 (`en_tokenize`): 使用正则表达式 `r'\w+|[^\w\s]'` 进行分词，能够较好地处理单词、标点和特殊字符。
- 中文 (`zh_tokenize`): 使用 `jieba.lcut` 进行分词。

### 1.3 词表构建 (`vocab.py`)

词表是模型理解文本的基础。`get_vocab` 函数负责根据训练数据动态构建词表：
1.  检查缓存: 首先检查指定的路径下是否存在已生成的词表 JSON 文件，如果存在则直接加载。
2.  加载数据: 如果词表不存在，则加载训练数据 (`train.json`)。
3.  分词与统计: 对训练数据中的所有中英文句子进行分词，并使用 `collections.Counter` 统计词频。
4.  构建词表: 初始化包含特殊标记 (`<pad>`, `<unk>`, `<sos>`, `<eos>`) 的 `id2vocab` 列表。然后，将词频超过阈值 (`thresh`) 的词语加入列表。
5.  生成映射: 根据 `id2vocab` 生成 `vocab2id` 字典。
6.  保存词表: 将生成的 `id2vocab` 和 `vocab2id` 保存为 JSON 文件，供后续使用。

### 1.4 数据加载 (`loader.py`)

为了高效地将数据输入模型，项目实现了自定义的 `Dataset` 和 `DataLoader`。
* **`NewsDataset`**:
    * 继承自 `torch.utils.data.Dataset`。
    * 在 `__init__` 中加载指定的数据文件（train/val/test）和词表。
    * `__getitem__` 负责根据索引获取一条中英文文本对，进行分词，并将词语转换为对应的索引列表。
* **`collate_fn`**:
    * 此函数在 `DataLoader` 内部被调用，用于将一个批次 (batch) 的数据样本（索引列表）整理成模型所需的张量格式。
    * **源端 (src_tensor)**: 将英文索引列表转换为 Tensor。然后使用 `pad_sequence` 进行批内填充，`batch_first=True`。 *(注意：代码实现并未添加 SOS/EOS 标记)*
    * **目标端输入 (tgt_tensor)**: 将中文索引列表转换为 Tensor，在**句首添加 `<sos>` 标记**，用于 Decoder 的输入（Teacher Forcing）。然后使用 `pad_sequence` 进行填充。
    * **目标端标签 (label_tensor)**: 将中文索引列表转换为 Tensor，在**句尾添加 `<eos>` 标记**，作为模型预测的目标。然后使用 `pad_sequence` 进行填充。
    * 返回 `src_tensor`, `tgt_tensor`, `label_tensor` 以及原始的中文文本列表 `zh_text` (用于评估)。
* **`get_loader`**: 封装了 `DataLoader` 的创建，设置了 `batch_size`, `shuffle` (训练时开启), `collate_fn`, 以及多进程加载 (`num_workers`, `pin_memory`, `persistent_workers`)。

## 2. Transformer 模型架构 (`transformer.py`)

本项目实现了带有现代优化技术的 Transformer 模型。

### 2.1 整体结构

模型遵循标准的 Encoder-Decoder 架构：
* **Encoder**: 由 N 个 `EncoderBlock` 堆叠而成。
* **Decoder**: 由 N 个 `DecoderBlock` 堆叠而成。
* **Embedding**: 输入词嵌入层，与Generator_with_weight_tying共享权重
* **Positional Encoding**: 标准的正弦/余弦位置编码。
* **Generator**: 最终的线性层，将 Decoder 输出映射到目标词表大小。

### 2.2 核心模块

* **`Embedding`**: 标准的 `nn.Embedding` 层，输出乘以 $\sqrt{d_{model}}$ 进行缩放，以平衡词嵌入和位置编码的量级。
* **`PositionEncording`**: 实现了标准的正弦/余弦位置编码，使用 `register_buffer` 存储预计算的位置编码矩阵 `pe`，不参与模型参数更新。
* **`MultiHeadAttention`**:
    * 实现了标准的多头自注意力机制。
    * 包含 Q, K, V 的线性投影层 (`q_proj`, `k_proj`, `v_proj`) 和输出线性层 (`out_linear`)。
    * `_attention` 静态方法负责计算缩放点积注意力分数、应用 mask、执行 softmax 和加权求和。
    * **KV Cache 实现**:
        * 在类中初始化了 `self.k_cache = []` 和 `self.v_cache = []`。
        * `forward` 方法增加了 `kv_cache=False` 参数。
        * 当 `kv_cache=True` 时 (用于推理)：计算当前步的 K, V 并 `append` 到 cache 列表；使用 `torch.cat` 拼接所有历史 K, V 用于注意力计算。
        * 此机制避免了对历史 K, V 的重复计算，将解码复杂度从 O(N²) 降为 O(N)。
    * **Post-LN**: `LayerNorm` 在**残差连接之后**应用 (`... + shortcut`)。
* **`FeedForwardNeutral`**:
    * 标准的前馈网络，包含两个线性层和 GELU 激活函数。
    * **Post-LN**: `LayerNorm` 在**残差连接之后**应用 (`... + x`)。

### 2.3 Encoder 和 Decoder

* **`EncoderBlock`**: 包含一个 `MultiHeadAttention` (自注意力) 和一个 `FeedForwardNeutral`。
* **`Encoder`**: 包含 Embedding, Positional Encoding, 和 N 个 `EncoderBlock`。`forward` 方法计算 padding mask 并依次通过各层。
* **`DecoderBlock`**: 包含**两个** `MultiHeadAttention` (自注意 `msa`，交叉注意 `cross_msa`) 和一个 `FeedForwardNeutral`。`forward` 方法接收 `kv_cache` 参数并传递给 `msa`。增加了 `clr_cache` 方法用于清空 `msa` 的缓存。
* **`Decoder`**: 包含 Embedding, Positional Encoding, 和 N 个 `DecoderBlock`。`forward` 方法计算组合 mask (padding + look-ahead) 并依次通过各层，传递 `kv_cache` 参数。增加了 `clr_cache` 方法用于清空所有 `DecoderBlock` 的缓存。

### 2.4 Generator 和 Weight Tying

* **`Generator`**: 标准的线性层。
* **`Generator_with_weight_tying`**: 实现了权重绑定，直接**引用 Decoder 的 Embedding 权重** (`embedding_weight`)，并在 `forward` 中计算矩阵乘法 (`x @ self.weight.t()`)。
* **`Transformer` 主类**:
    * 根据 `weight_tying` 参数选择 Generator。
    * 提供了 `encoding`, `predict`, `predict_with_kv_cache`, `clr_cache` 等方法。

## 3. 训练与推理 (`translator.py`)

`Translator` 类封装了整个流程。

### 3.1 初始化

* 加载词表。
* 使用 `make_model` 函数构建 Transformer 模型（启用 `weight_tying=True`）并加载最优权重（如果存在）。
* 定义损失函数 `nn.CrossEntropyLoss` (带标签平滑)。
* 定义优化器 `AdamW`。
* 定义学习率调度器：**Warmup (LinearLR) + Cosine Annealing (CosineAnnealingLR)** 组合策略。

### 3.2 训练 (`train`)

* 标准的 PyTorch 训练循环。
* 前向传播计算 `loss`。
* 反向传播 (`loss.backward()`)。
* **梯度裁剪**: 使用 `torch.nn.utils.clip_grad_norm_` 限制梯度范数。
* 优化器和学习率调度器步进。
* 定期在验证集上评估 BLEU 分数。
* 保存最优模型 (`best.pt`) 并实现早停。

### 3.3 推理 (`predict` 和 `predict_with_kv_cache`)

* **`predict` (无 KV Cache)**: 标准自回归解码，每次将完整已生成序列输入 Decoder。
* **`predict_with_kv_cache` (使用 KV Cache)**:
    * 推理前调用 `self.model.clr_cache()`。
    * 每次只将**上一步生成的 token** 输入 Decoder (`kv_cache=True`)。
    * 收集每步生成的 token 最后拼接。实现正确且高效。

### 3.4 评估 (`evaluate`)

* 使用 `sacrebleu.corpus_bleu` 计算 BLEU 分数，`tokenize='zh'`。

```