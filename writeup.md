# CS336 Assignment 1 (Basics): Writeup

> **说明**：本文件汇总了作业中所有需要书面回答的问题（Written Questions）以及需要实现的代码模块（Coding Tasks）。
> 代码实现写在 `cs336_basics/` 目录中，并通过 `tests/adapters.py` 连接到测试。

---

## Section 2: Byte-Pair Encoding (BPE) Tokenizer

### 📝 Problem `unicode1` — 理解 Unicode（1 分）

**(a)** `chr(0)` 返回什么 Unicode 字符？

> **回答**：

**(b)** 这个字符的 `__repr__()` 字符串表示与打印表示有何不同？

> **回答**：

**(c)** 当这个字符出现在文本中时会发生什么？

> **回答**：

---

### 📝 Problem `unicode2` — Unicode 编码（3 分）

**(a)** 为什么更倾向于在 UTF-8 编码的字节上训练 tokenizer，而不是 UTF-16 或 UTF-32？

> **回答**：

**(b)** 以下函数有什么错误？提供一个产生错误结果的输入示例。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```

> **示例输入**：
>
> **错误原因**：

**(c)** 给出一个不能解码为任何 Unicode 字符的两字节序列。

> **示例**：
>
> **解释**：

---

### 💻 Problem `train_bpe` — BPE Tokenizer 训练（15 分）

**任务**：实现 `train_bpe(input_path, vocab_size, special_tokens)` 函数。

- **输入**：文本文件路径、最大词汇表大小、特殊 token 列表
- **输出**：
  - `vocab: dict[int, bytes]`（token ID → token bytes）
  - `merges: list[tuple[bytes, bytes]]`（按创建顺序排列的 BPE merge 列表）
- **测试**：`uv run pytest tests/test_train_bpe.py`
- **Adapter**：`adapters.run_train_bpe`

---

### 📝 Problem `train_bpe_tinystories` — 在 TinyStories 上训练 BPE（2 分）

**(a)** 在 TinyStories 数据集上训练 BPE tokenizer（vocab_size=10,000，包含 `<|endoftext|>` 特殊 token）。训练耗时和内存是多少？词汇表中最长的 token 是什么？它合理吗？

> **回答**：

**(b)** 对代码进行性能分析（profiling）。tokenizer 训练过程中哪个部分最耗时？

> **回答**：

---

### 📝 Problem `train_bpe_expts_owt` — 在 OpenWebText 上训练 BPE（2 分）

**(a)** 在 OpenWebText 上训练 BPE tokenizer（vocab_size=32,000）。词汇表中最长的 token 是什么？它合理吗？

> **回答**：

**(b)** 对比在 TinyStories 和 OpenWebText 上训练得到的 tokenizer，有何异同？

> **回答**：

---

### 💻 Problem `tokenizer` — 实现 Tokenizer（15 分）

**任务**：实现 `Tokenizer` 类，支持：

- `__init__(self, vocab, merges, special_tokens=None)`
- `from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)` （类方法）
- `encode(self, text: str) -> list[int]`
- `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]`（内存高效版本）
- `decode(self, ids: list[int]) -> str`

- **测试**：`uv run pytest tests/test_tokenizer.py`
- **Adapter**：`adapters.get_tokenizer`

---

### 📝 Problem `tokenizer_experiments` — Tokenizer 实验（4 分）

**(a)** 分别从 TinyStories 和 OpenWebText 各采样 10 篇文档，用对应 tokenizer 编码。各自的压缩比（bytes/token）是多少？

> **回答**：

**(b)** 如果用 TinyStories tokenizer 对 OpenWebText 样本进行编码，会发生什么？压缩比如何变化？

> **回答**：

**(c)** 估算 tokenizer 的吞吐量（bytes/second）。处理完整 Pile 数据集（825GB）需要多长时间？

> **回答**：

**(d)** 用训练好的 tokenizer 分别编码 TinyStories 和 OpenWebText 的训练集和验证集，保存为 NumPy `uint16` 数组。为什么 `uint16` 是合适的选择？

> **回答**：

---

## Section 3: Transformer 语言模型架构

### 💻 Problem `linear` — 实现 Linear 模块（1 分）

**任务**：实现 `Linear` 类（继承 `nn.Module`，不含 bias，使用截断正态分布初始化）。

- **测试**：`uv run pytest -k test_linear`
- **Adapter**：`adapters.run_linear`

---

### 💻 Problem `embedding` — 实现 Embedding 模块（1 分）

**任务**：实现 `Embedding` 类（继承 `nn.Module`，使用截断正态分布初始化）。

- **测试**：`uv run pytest -k test_embedding`
- **Adapter**：`adapters.run_embedding`

---

### 💻 Problem `rmsnorm` — 实现 RMSNorm（1 分）

**任务**：实现 RMSNorm（Root Mean Square Layer Normalization），需上溯到 float32 计算。

$$\bar{a}_i = \frac{g_i \cdot a_i}{\text{RMS}(a)}, \quad \text{RMS}(a) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} a_i^2 + \varepsilon}$$

- **测试**：`uv run pytest -k test_rmsnorm`
- **Adapter**：`adapters.run_rmsnorm`

---

### 💻 Problem `positionwise_feedforward` — 实现 SwiGLU FFN（2 分）

**任务**：实现 SwiGLU 前馈网络：

$$\text{FFN}(x) = (\text{SiLU}(W_1 x) \odot W_3 x) W_2$$

其中 $d_{ff} \approx \frac{8}{3} d_{model}$（向上取 64 的整数倍）。

- **测试**：`uv run pytest -k test_swiglu`
- **Adapter**：`adapters.run_swiglu`

---

### 💻 Problem `rope` — 实现 RoPE（2 分）

**任务**：实现 `RotaryPositionalEmbedding` 类，支持任意批次维度。

- **接口**：`__init__(self, theta, d_k, max_seq_len, device=None)` 和 `forward(self, x, token_positions)`
- **测试**：`uv run pytest -k test_rope`
- **Adapter**：`adapters.run_rope`

---

### 💻 Problem `softmax` — 实现 Softmax（1 分）

**任务**：实现数值稳定的 softmax（减去最大值）。

- **测试**：`uv run pytest -k test_softmax_matches_pytorch`
- **Adapter**：`adapters.run_softmax`

---

### 💻 Problem `scaled_dot_product_attention` — 实现 Scaled Dot-Product Attention（5 分）

**任务**：实现缩放点积注意力，支持任意批次维度和可选的 boolean mask。

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- **测试**：`uv run pytest -k test_scaled_dot_product_attention` 和 `uv run pytest -k test_4d_scaled_dot_product_attention`
- **Adapter**：`adapters.run_scaled_dot_product_attention`

---

### 💻 Problem `multihead_self_attention` — 实现因果多头自注意力（5 分）

**任务**：实现带因果掩码和 RoPE 的多头自注意力（继承 `nn.Module`），$d_k = d_v = d_{model}/h$。

- **测试**：`uv run pytest -k test_multihead_self_attention`
- **Adapter**：`adapters.run_multihead_self_attention`

---

### 💻 Problem `transformer_block` — 实现 Transformer Block（3 分）

**任务**：实现 Pre-norm Transformer Block：

$$z = x + \text{MHA}(\text{RMSNorm}(x))$$
$$y = z + \text{FFN}(\text{RMSNorm}(z))$$

- **测试**：`uv run pytest -k test_transformer_block`
- **Adapter**：`adapters.run_transformer_block`

---

### 💻 Problem `transformer_lm` — 实现完整 Transformer LM（3 分）

**任务**：组装完整的 Transformer 语言模型（Token Embedding → num_layers Transformer Blocks → RMSNorm → LM Head）。

- **参数**：`vocab_size`, `context_length`, `num_layers`, `d_model`, `num_heads`, `d_ff`
- **测试**：`uv run pytest -k test_transformer_lm`
- **Adapter**：`adapters.run_transformer_lm`

---

### 📝 Problem `transformer_accounting` — Transformer 资源计算（5 分）

以 GPT-2 XL 配置为参考（`vocab_size`=50257, `context_length`=1024, `num_layers`=48, `d_model`=1600, `num_heads`=25, `d_ff`=4288）：

**(a)** 该模型有多少可训练参数？单精度浮点加载需要多少内存？

> **回答**：

**(b)** 列出一次前向传播所有的矩阵乘法，总共需要多少 FLOPs？

> **矩阵乘法列表**：
>
> **总 FLOPs**：

**(c)** 哪些部分占用 FLOPs 最多？

> **回答**：

**(d)** 对 GPT-2 Small/Medium/Large 重复分析，随着模型增大，各部分 FLOPs 比例如何变化？

| 模型 | 参数 | 注意力 FLOPs 比例 | FFN FLOPs 比例 | 其他 |
|------|------|-------------------|----------------|------|
| GPT-2 Small (12L, 768d, 12h) | | | | |
| GPT-2 Medium (24L, 1024d, 16h) | | | | |
| GPT-2 Large (36L, 1280d, 20h) | | | | |
| GPT-2 XL (48L, 1600d, 25h) | | | | |

> **分析**：

**(e)** 将 GPT-2 XL 的 context length 增加到 16,384，总 FLOPs 如何变化？各组件的相对比例如何变化？

> **回答**：

---

## Section 4: 训练 Transformer LM

### 💻 Problem `cross_entropy` — 实现交叉熵损失（1 分）

**任务**：实现数值稳定的交叉熵损失（使用 log-sum-exp 技巧）：

$$\ell_i = -\log \text{softmax}(o_i)[x_{i+1}]$$

- **测试**：`uv run pytest -k test_cross_entropy`
- **Adapter**：`adapters.run_cross_entropy`

---

### 📝 Problem `learning_rate_tuning` — SGD 学习率调试（1 分）

使用 SGD 以学习率 `1e1`, `1e2`, `1e3` 各训练 10 步，观察 loss 的变化：

> **lr=1e1 结果**：
>
> **lr=1e2 结果**：
>
> **lr=1e3 结果**：
>
> **总结**：

---

### 💻 Problem `adamw` — 实现 AdamW 优化器（2 分）

**任务**：实现 AdamW（继承 `torch.optim.Optimizer`），参数包括 `lr`, `betas`, `eps`, `weight_decay`。

- **测试**：`uv run pytest -k test_adamw`
- **Adapter**：`adapters.get_adamw_cls`

---

### 📝 Problem `adamw_accounting` — AdamW 资源计算（2 分）

**(a)** 运行 AdamW 需要多少峰值内存？（分解为参数、激活、梯度、优化器状态）

> **参数内存**：
>
> **激活内存**：
>
> **梯度内存**：
>
> **优化器状态**：
>
> **总计**：

**(b)** 对 GPT-2 XL 实例化答案，得到仅关于 `batch_size` 的表达式，最大 batch size 是多少（80GB 内存限制）？

> **表达式**：`a · batch_size + b = `
>
> **最大 batch_size**：

**(c)** 运行一步 AdamW 需要多少 FLOPs？

> **回答**：

**(d)** 在单张 H100（495 TeaFLOP/s，50% MFU）上训练 GPT-2 XL 400K 步（batch_size=1024）需要多少小时？

> **回答**：

---

### 💻 Problem `learning_rate_schedule` — 实现余弦学习率调度（1 分）

**任务**：实现带 warmup 的余弦退火学习率调度函数，参数为 `t`, `alpha_max`, `alpha_min`, `T_w`, `T_c`。

- **测试**：`uv run pytest -k test_get_lr_cosine_schedule`
- **Adapter**：`adapters.get_lr_cosine_schedule`

---

### 💻 Problem `gradient_clipping` — 实现梯度裁剪（1 分）

**任务**：实现梯度裁剪（基于全局 L2 范数，`eps=1e-6`）。

- **测试**：`uv run pytest -k test_gradient_clipping`
- **Adapter**：`adapters.run_gradient_clipping`

---

## Section 5: 训练循环

### 💻 Problem `data_loading` — 实现数据加载（2 分）

**任务**：实现批次数据采样函数，从 numpy token 数组中随机采样 `(batch_size, context_length)` 的输入和目标 tensor（使用 `np.memmap` 内存映射）。

- **测试**：`uv run pytest -k test_get_batch`
- **Adapter**：`adapters.run_get_batch`

---

### 💻 Problem `checkpointing` — 实现模型检查点（1 分）

**任务**：实现以下两个函数：

- `save_checkpoint(model, optimizer, iteration, out)`
- `load_checkpoint(src, model, optimizer) -> int`（返回迭代次数）

- **测试**：`uv run pytest -k test_checkpointing`
- **Adapter**：`adapters.run_save_checkpoint` 和 `adapters.run_load_checkpoint`

---

### 💻 Problem `training_together` — 组合训练脚本（4 分）

**任务**：编写完整的训练脚本，支持：

- 可配置的模型和优化器超参数
- 使用 `np.memmap` 内存高效加载大型数据集
- 定期序列化 checkpoint
- 定期记录训练和验证性能

---

## Section 6: 文本生成

### 💻 Problem `decoding` — 实现解码器（3 分）

**任务**：实现文本生成函数，支持：

- 从用户提供的 prompt 开始生成
- 最大生成 token 数限制
- Temperature scaling（温度缩放）
- Top-p（nucleus）采样

---

## Section 7: 实验

### 💻 Problem `experiment_log` — 实验日志（3 分）

**任务**：创建实验追踪基础设施，记录所有实验的 loss 曲线（关于梯度步数和 wall-clock 时间）。

---

### 📝 Problem `learning_rate` — 调优学习率（3 分）

**(a)** 对 TinyStories 进行学习率超参数扫描，报告最终损失。

> **搜索策略**：
>
> **学习率扫描结果**（附学习曲线）：

**(b)** 分析学习率发散点与最佳学习率的关系（"edge of stability"）。

> **分析**：

---

### 📝 Problem `batch_size_experiment` — Batch Size 实验（1 分）

从 batch size=1 到 GPU 内存上限，尝试多个 batch size（包含典型值 64、128）。

> **结果**（附学习曲线）：
>
> **讨论**：

---

### 📝 Problem `generate` — 生成文本（1 分）

使用训练好的 TinyStories 模型生成至少 256 tokens 的文本。

> **生成文本**：
>
> **流畅度评价**：
>
> **影响输出质量的因素**（至少两点）：

---

### 📝 Problem `layer_norm_ablation` — 去除 RMSNorm 实验（1 分）

去除 Transformer 中所有 RMSNorm 后重新训练：

> **原始最优学习率下的结果**（附学习曲线）：
>
> **降低学习率后是否能稳定训练**（附学习曲线）：
>
> **总结 RMSNorm 的影响**：

---

### 📝 Problem `pre_norm_ablation` — Post-Norm 实验（1 分）

将 Pre-norm 改为 Post-norm 后重新训练：

> **学习曲线对比**：

---

### 📝 Problem `no_pos_emb` — NoPE 实验（1 分）

去除 RoPE 位置编码（NoPE），对比 RoPE 和 NoPE 的性能：

> **学习曲线对比**：

---

### 📝 Problem `swiglu_ablation` — SwiGLU vs. SiLU 实验（1 分）

对比 SwiGLU FFN 和 SiLU FFN（$d_{ff} = 4 \times d_{model}$，参数量对齐）：

> **学习曲线对比**：
>
> **讨论**：

---

### 📝 Problem `main_experiment` — OpenWebText 实验（2 分）

在 OpenWebText 上训练，与 TinyStories 对比：

> **学习曲线**：
>
> **与 TinyStories 的 loss 差异及解读**：
>
> **生成文本样例及流畅度分析**：

---

### 📝 Problem `leaderboard` — Leaderboard（6 分）

在 OpenWebText 上训练，45 分钟内（B200）最小化验证 loss，目标超过 5.0 baseline。

> **最终验证 loss**：
>
> **学习曲线**（x 轴为 wall-clock 时间，≤45 分钟）：
>
> **做了哪些改进**：

---

## 分数汇总

| 问题 | 类型 | 分值 |
|------|------|------|
| `unicode1` | Written | 1 |
| `unicode2` | Written | 3 |
| `train_bpe` | Coding | 15 |
| `train_bpe_tinystories` | Written | 2 |
| `train_bpe_expts_owt` | Written | 2 |
| `tokenizer` | Coding | 15 |
| `tokenizer_experiments` | Written | 4 |
| `linear` | Coding | 1 |
| `embedding` | Coding | 1 |
| `rmsnorm` | Coding | 1 |
| `positionwise_feedforward` | Coding | 2 |
| `rope` | Coding | 2 |
| `softmax` | Coding | 1 |
| `scaled_dot_product_attention` | Coding | 5 |
| `multihead_self_attention` | Coding | 5 |
| `transformer_block` | Coding | 3 |
| `transformer_lm` | Coding | 3 |
| `transformer_accounting` | Written | 5 |
| `cross_entropy` | Coding | 1 |
| `learning_rate_tuning` | Written | 1 |
| `adamw` | Coding | 2 |
| `adamw_accounting` | Written | 2 |
| `learning_rate_schedule` | Coding | 1 |
| `gradient_clipping` | Coding | 1 |
| `data_loading` | Coding | 2 |
| `checkpointing` | Coding | 1 |
| `training_together` | Coding | 4 |
| `decoding` | Coding | 3 |
| `experiment_log` | Coding | 3 |
| `learning_rate` | Written | 3 |
| `batch_size_experiment` | Written | 1 |
| `generate` | Written | 1 |
| `layer_norm_ablation` | Written | 1 |
| `pre_norm_ablation` | Written | 1 |
| `no_pos_emb` | Written | 1 |
| `swiglu_ablation` | Written | 1 |
| `main_experiment` | Written | 2 |
| `leaderboard` | Written | 6 |
| **总计** | | **~87** |
