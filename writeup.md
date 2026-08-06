# CS336 Assignment 1 (Basics): Writeup

> **说明**：本文件汇总了作业中所有需要书面回答的问题（Written Questions）以及需要实现的代码模块（Coding Tasks）。
> 代码实现写在 `cs336_basics/` 目录中，并通过 `tests/adapters.py` 连接到测试。

## 当前完成状态

| 部分 | 状态 | 说明 |
|---|---|---|
| Section 2 BPE / Tokenizer | 基本完成 | 代码通过测试；书面题已根据现有 tokenizer、profile log 和样本统计补充 |
| Section 3 Transformer LM | 完成 | 代码通过 `tests/test_model.py` |
| Section 4 Optimizer / Loss / Schedule | 完成 | AdamW、cross entropy、LR schedule、gradient clipping 通过测试 |
| Section 5 Training Loop | 完成 | data loading、checkpointing、training script 通过测试 |
| Section 6 Decoding | 完成 | temperature / top-p generation 已实现 |
| Section 7.1-7.2 TinyStories | 完成到低资源 TinyStories 实验 | 已完成 overfit debug、LR sweep、batch sweep、final run 和文本生成 |
| Section 7.3 Ablations | 待实验 | 下方保留可直接填充的实验模板 |
| Section 7.4 OpenWebText / Leaderboard | 待实验 | 下方保留可直接填充的实验模板 |

代码验证：

```bash
uv run pytest      # 46 passed, 2 skipped
uv run ruff check . # All checks passed
```

---

## Section 2: Byte-Pair Encoding (BPE) Tokenizer

### 📝 Problem `unicode1` — 理解 Unicode（1 分）

**(a)** `chr(0)` 返回什么 Unicode 字符？

> **回答**：`chr(0)` 返回 Unicode code point U+0000，也就是 null character，常写作 `NUL` 或 `\x00`。它是一个控制字符，不是普通可见字符。

**(b)** 这个字符的 `__repr__()` 字符串表示与打印表示有何不同？

> **回答**：`repr(chr(0))` 会显示为 `'\x00'`，也就是可读的转义表示；但直接 `print(chr(0))` 时通常看不到任何可见字符，因为 null character 本身不产生可见 glyph。

**(c)** 当这个字符出现在文本中时会发生什么？

> **回答**：在 Python `str` 中它可以正常存在，长度也会被计入。但在一些旧的 C 风格字符串接口、终端、编辑器或文件处理工具中，null byte 可能被当作字符串结束标记或不可见控制字符，从而造成显示、截断或处理异常。

---

### 📝 Problem `unicode2` — Unicode 编码（3 分）

**(a)** 为什么更倾向于在 UTF-8 编码的字节上训练 tokenizer，而不是 UTF-16 或 UTF-32？

> **回答**：UTF-8 是可变长编码，ASCII 字符只占 1 byte，并且向后兼容 ASCII；英文和 web text 中大量常见字符会更紧凑。UTF-16/UTF-32 会引入大量 `0x00` 或固定宽度字节，对 byte-level BPE 来说会浪费词表容量，也会让同一个文本产生更多无意义的低层字节模式。UTF-8 还具有自同步性质：非 ASCII 字符虽然占多个 byte，但这些 byte 序列可以被 BPE 学成稳定 token。

**(b)** 以下函数有什么错误？提供一个产生错误结果的输入示例。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```

> **示例输入**：`"é".encode("utf-8")`，即 `b"\\xc3\\xa9"`。
>
> **错误原因**：UTF-8 的一个 Unicode 字符可能由多个 byte 共同表示。这个函数把每个 byte 单独拿出来 decode，例如 `bytes([0xC3]).decode("utf-8")` 本身就是不完整的 UTF-8 序列，会抛出 `UnicodeDecodeError`。正确做法是对完整的 bytestring 一次性 decode：`bytestring.decode("utf-8")`。

**(c)** 给出一个不能解码为任何 Unicode 字符的两字节序列。

> **示例**：`b"\\x80\\x80"`。
>
> **解释**：在 UTF-8 中，`0x80` 到 `0xBF` 是 continuation byte，只能出现在多字节序列的后续位置，不能作为第一个 byte。因此 `b"\\x80\\x80"` 不是合法 UTF-8 编码，无法解码成 Unicode 字符串。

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

> **回答**：当前仓库保留的 TinyStories profile log 显示，`train_bpe` 累计耗时约 `116.963s`。该 profile log 没有保存 `tracemalloc` 的 peak memory 字段；若需要提交精确内存数，可重新运行 `uv run python train_tinystories.py`，脚本会打印 `Peak memory`。
>
> 当前 TinyStories tokenizer 的 vocab size 为 `10000`。词汇表中最长 token 是 `' accomplishment'`，长度为 `15` bytes。这个结果是合理的：TinyStories 是儿童故事数据，常见英文单词和带前导空格的英文词会被 BPE 合并成较长 token。

**(b)** 对代码进行性能分析（profiling）。tokenizer 训练过程中哪个部分最耗时？

> **回答**：profile 结果显示，主要瓶颈在 BPE 主循环里反复寻找最高频 pair 和执行 merge。TinyStories profile 中 `builtins.max` 约占 `62.562s`，`merge_pair` 约占 `20.278s`；OWT profile 中 `builtins.max` 和排序 key lambda 更明显，占据绝大部分时间。这说明朴素地每轮全量扫描 pair frequency 会很慢，优化方向是维护更高效的 priority queue / heap、增量更新 pair 频率，并减少 Python 层对象操作。

---

### 📝 Problem `train_bpe_expts_owt` — 在 OpenWebText 上训练 BPE（2 分）

**(a)** 在 OpenWebText 上训练 BPE tokenizer（vocab_size=32,000）。词汇表中最长的 token 是什么？它合理吗？

> **回答**：当前 OWT tokenizer 的 vocab size 为 `32000`。词汇表中最长 token 的 byte 长度为 `64`，解码后显示为类似 `'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ'` 的重复 mojibake 片段。这个结果在 web-scraped 数据上是可以理解的：OpenWebText 包含网页噪声、编码错误、重复模板、乱码和非自然语言片段；BPE 只按频率合并 byte 序列，因此会把高频乱码模式也学成 token。

**(b)** 对比在 TinyStories 和 OpenWebText 上训练得到的 tokenizer，有何异同？

> **回答**：TinyStories tokenizer 更偏向儿童故事风格：常见简单英文词、叙事短语和带前导空格的普通单词更容易成为 token，例如 `' accomplishment'`。OpenWebText tokenizer 面对的是更复杂的网页文本，因此词表中会包含更多新闻/论坛/代码/URL/数字/乱码相关 token。两者都是 byte-level BPE，所以都能覆盖任意 Unicode 文本；区别在于压缩效率和词表内容会强烈依赖训练语料分布。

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

> **回答**：使用本地验证集各取 10 篇非空文档估算：
>
> | tokenizer / sample | bytes | tokens | bytes/token |
> |---|---:|---:|---:|
> | TinyStories tokenizer on TinyStories sample | `10,778` | `2,687` | `4.01` |
> | OpenWebText tokenizer on OWT sample | `50,460` | `11,201` | `4.50` |
>
> OWT 的 bytes/token 略高，说明它在网页文本上学到了一些较长 token；TinyStories 文本更简单，但 tokenizer 词表也更小。

**(b)** 如果用 TinyStories tokenizer 对 OpenWebText 样本进行编码，会发生什么？压缩比如何变化？

> **回答**：用 TinyStories tokenizer 编码相同 OWT 样本时，`50,460` bytes 被编码成 `14,821` tokens，bytes/token 下降到 `3.40`。也就是说 token 数明显增加，压缩率变差。原因是 TinyStories tokenizer 的词表主要覆盖儿童故事常见表达，对 OWT 中的网页噪声、专有名词、数字、URL、论坛格式和复杂词汇不够匹配。

**(c)** 估算 tokenizer 的吞吐量（bytes/second）。处理完整 Pile 数据集（825GB）需要多长时间？

> **回答**：使用优化后的 tokenizer 在 TinyStories train 前 `1MB` 文本上测试，吞吐量约为 `10.0 MB/s`。按这个速度粗略估算，处理 `825GB` 文本需要：
>
> $$
> \frac{825 \times 10^9\text{ bytes}}{1.0\times10^7\text{ bytes/s}}
> \approx 8.25\times10^4\text{ s}
> \approx 22.9\text{ hours}.
> $$
>
> 这是单机、本地 Python 实现上的粗略估计；真实吞吐会受到磁盘 IO、文本分布、special token 频率、并行化和缓存命中率影响。

**(d)** 用训练好的 tokenizer 分别编码 TinyStories 和 OpenWebText 的训练集和验证集，保存为 NumPy `uint16` 数组。为什么 `uint16` 是合适的选择？

> **回答**：`uint16` 可以表示 `0` 到 `65535`。TinyStories tokenizer 的 vocab size 是 `10000`，OWT tokenizer 的 vocab size 是 `32000`，都小于 `65536`，因此每个 token ID 都能放进 `uint16`。相比 `int32` 或 `int64`，`uint16` 显著减少磁盘空间和内存带宽；相比 `uint8`，它又有足够范围容纳 10K/32K 词表。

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

> **中文回答**：该模型共有约 **1,640,452,800** 个可训练参数，约 **1.64B**。若每个参数使用 float32（4 bytes）存储，仅加载模型参数需要约 **6.56 GB**（约 **6.11 GiB**）显存/内存。
>
> **English answer**: The model has **1,640,452,800** trainable parameters, about **1.64B** parameters. With float32 parameters (4 bytes each), loading only the model weights requires about **6.56 GB** (about **6.11 GiB**) of memory.

参数量计算公式 / Parameter count formula:

$$
2Vd + L(4d^2 + 3dd_{ff} + 2d) + d
$$

其中两项 $Vd$ 分别来自 token embedding 和 LM head；每层有 $Q,K,V,O$ 四个 attention 矩阵、SwiGLU 的三个 FFN 矩阵，以及两个 RMSNorm gain 向量。

**(b)** 列出一次前向传播所有的矩阵乘法，总共需要多少 FLOPs？

> **中文回答**：假设 batch size 为 1，序列长度为 `context_length = n = 1024`，GPT-2 XL 形状模型一次前向传播的矩阵乘法总 FLOPs 约为 **3.517 × 10¹² FLOPs**。
>
> **English answer**: Assuming batch size 1 and sequence length `context_length = n = 1024`, one forward pass of the GPT-2 XL-shaped model requires about **3.517 × 10¹² FLOPs** from matrix multiplications.

矩阵乘法列表 / Matrix multiply list:

| 组件 / Component | FLOPs 公式 / Formula | GPT-2 XL FLOPs |
|---|---:|---:|
| Q/K/V projections | $3 \cdot 2nd^2L$ | $7.550 \times 10^{11}$ |
| Attention scores $QK^\top$ | $2n^2dL$ | $1.611 \times 10^{11}$ |
| Attention weighted sum $AV$ | $2n^2dL$ | $1.611 \times 10^{11}$ |
| Attention output projection | $2nd^2L$ | $2.517 \times 10^{11}$ |
| SwiGLU $W_1,W_3$ | $2 \cdot 2ndd_{ff}L$ | $1.349 \times 10^{12}$ |
| SwiGLU $W_2$ | $2ndd_{ff}L$ | $6.744 \times 10^{11}$ |
| LM head | $2ndV$ | $1.647 \times 10^{11}$ |
| **Total** |  | **$3.517 \times 10^{12}$** |

**(c)** 哪些部分占用 FLOPs 最多？

> **中文回答**：在 context length 为 1024 时，**SwiGLU FFN** 占比最高，约 **57.5%**；其次是 attention 的线性投影（Q/K/V/O），约 **28.6%**。真正二次复杂度的 attention 矩阵乘法（$QK^\top$ 和 $AV$）约占 **9.2%**。
>
> **English answer**: At context length 1024, the **SwiGLU FFN** dominates, taking about **57.5%** of the FLOPs. The attention linear projections (Q/K/V/O) are next at about **28.6%**, while the quadratic attention matmuls ($QK^\top$ and $AV$) take about **9.2%**.

**(d)** 对 GPT-2 Small/Medium/Large 重复分析，随着模型增大，各部分 FLOPs 比例如何变化？

这里的 $d_{ff}$ 使用 assignment 架构中的近似值：最接近 $\frac{8}{3}d$ 的 64 的倍数。

Here $d_{ff}$ follows the assignment architecture: the nearest multiple of 64 to $\frac{8}{3}d$.

| 模型 / Model | $d_{ff}$ | 总 FLOPs / Total FLOPs | QKV/O 投影 / Projections | Attention $QK^\top,AV$ | FFN | LM head |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 Small (12L, 768d, 12h) | 2048 | $2.916 \times 10^{11}$ | 19.9% | 13.3% | 39.8% | 27.1% |
| GPT-2 Medium (24L, 1024d, 16h) | 2752 | $8.302 \times 10^{11}$ | 24.8% | 12.4% | 50.1% | 12.7% |
| GPT-2 Large (36L, 1280d, 20h) | 3392 | $1.769 \times 10^{12}$ | 27.3% | 10.9% | 54.3% | 7.4% |
| GPT-2 XL (48L, 1600d, 25h) | 4288 | $3.517 \times 10^{12}$ | 28.6% | 9.2% | 57.5% | 4.7% |

> **中文分析**：随着模型变大（更大的 $d_{model}$ 和更多层数），FFN 和 attention projection 这类 $O(nd^2)$ 或 $O(ndd_{ff})$ 项占比上升；LM head 的占比下降，因为 vocab size 固定而模型内部计算增长更快。在 context length 固定为 1024 时，二次 attention 项 $O(n^2d)$ 的相对占比也逐渐下降。
>
> **English analysis**: As the model grows (larger $d_{model}$ and more layers), the FFN and attention projection terms, which scale like $O(nd^2)$ or $O(ndd_{ff})$, take a larger share. The LM head share decreases because the vocabulary size is fixed while internal model computation grows faster. With context length fixed at 1024, the quadratic attention terms $O(n^2d)$ also become proportionally smaller.

**(e)** 将 GPT-2 XL 的 context length 增加到 16,384，总 FLOPs 如何变化？各组件的相对比例如何变化？

> **中文回答**：将 GPT-2 XL 的 context length 从 1,024 增加到 16,384 后，一次前向传播 FLOPs 从约 **3.52 × 10¹²** 增加到约 **1.34 × 10¹⁴**，约为原来的 **38.0 倍**。attention 的 $QK^\top$ 和 $AV$ 项因为按 $n^2$ 增长而成为主导，占比约 **61.7%**；FFN 降到约 **24.2%**，attention projections 约 **12.1%**，LM head 约 **2.0%**。
>
> **English answer**: Increasing GPT-2 XL's context length from 1,024 to 16,384 raises one forward pass from about **3.52 × 10¹²** FLOPs to about **1.34 × 10¹⁴** FLOPs, about **38.0×** larger. The $QK^\top$ and $AV$ attention terms dominate because they scale quadratically with sequence length, reaching about **61.7%** of total FLOPs; the FFN falls to about **24.2%**, attention projections to about **12.1%**, and the LM head to about **2.0%**.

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

> **lr=1e1 结果**：loss 稳定下降，从约 `26.27` 降到约 `3.53`，说明这个学习率可以收敛，但下降速度相对温和。
>
> **lr=1e2 结果**：loss 在第一步后几乎不变，随后迅速下降到接近 `0`（约 `2.44e-23`），是这三个学习率里最快收敛的设置。
>
> **lr=1e3 结果**：loss 快速发散，从约 `26.27` 增长到约 `2.44e18`，说明学习率过大导致更新严重 overshoot。
>
> **总结**：在这个 toy example 中，`1e1` 稳定但较慢，`1e2` 收敛最快，`1e3` 发散；学习率过小会训练慢，适中的学习率能快速下降，过大的学习率会让 loss 爆炸。

---

### 💻 Problem `adamw` — 实现 AdamW 优化器（2 分）

**任务**：实现 AdamW（继承 `torch.optim.Optimizer`），参数包括 `lr`, `betas`, `eps`, `weight_decay`。

- **测试**：`uv run pytest -k test_adamw`
- **Adapter**：`adapters.get_adamw_cls`

---

### 📝 Problem `adamw_accounting` — AdamW 资源计算（2 分）

**(a)** 运行 AdamW 需要多少峰值内存？（分解为参数、激活、梯度、优化器状态）

令 batch size 为 $B$，context length 为 $n$，层数为 $L$，hidden size 为 $d$，head 数为 $h$，vocab size 为 $V$，并按题目假设 $d_{ff}=\frac{8}{3}d$。

参数量为：

$$
P = 2Vd + L(4d^2 + 3dd_{ff} + 2d) + d
  = 2Vd + L(12d^2 + 2d) + d.
$$

其中 $2Vd$ 来自 token embedding 和 LM head；每层的 $4d^2$ 来自 Q/K/V/O projection，$3dd_{ff}$ 来自 SwiGLU 的三个矩阵，$2d$ 来自两个 RMSNorm。

> **参数内存**：$4P$ bytes。
>
> **激活内存**：
>
> $$
> 4B\left[L\left(8nd + 4nd_{ff} + 2hn^2\right) + nd + 2nV\right]\text{ bytes}
> $$
>
> 代入 $d_{ff}=\frac{8}{3}d$：
>
> $$
> 4B\left[L\left(\frac{56}{3}nd + 2hn^2\right) + nd + 2nV\right]\text{ bytes}.
> $$
>
> **梯度内存**：$4P$ bytes。
>
> **优化器状态**：AdamW 为每个参数保存一阶矩 $m$ 和二阶矩 $v$，因此为 $8P$ bytes。
>
> **总计**：
>
> $$
> 16P + 4B\left[L\left(\frac{56}{3}nd + 2hn^2\right) + nd + 2nV\right]\text{ bytes}.
> $$

**(b)** 对 GPT-2 XL 实例化答案，得到仅关于 `batch_size` 的表达式，最大 batch size 是多少（80GB 内存限制）？

对 GPT-2 XL：$V=50257, n=1024, L=48, d=1600, h=25$，按本题假设 $d_{ff}=\frac{8}{3}d$。

> **表达式**：
>
> $$
> \text{memory}(B) \approx 16.36\text{ GB}\cdot B + 26.17\text{ GB}.
> $$
>
> **最大 batch_size**：在 80GB 限制下，最大整数 batch size 为 **3**。

**(c)** 运行一步 AdamW 需要多少 FLOPs？

> **回答**：AdamW 每个参数大约需要 **14 FLOPs**，因此总 FLOPs 约为
>
> $$
> 14P.
> $$
>
> 简要分解：weight decay 约 2 FLOPs；更新一阶矩 $m$ 约 3 FLOPs；更新二阶矩 $v$ 约 4 FLOPs；最终参数更新（含 $\sqrt{v}$、加 $\epsilon$、除法、乘学习率、减法）约 5 FLOPs。对 GPT-2 XL，$P\approx1.636\times10^9$，AdamW 单步约为 $2.29\times10^{10}$ FLOPs，远小于模型 forward/backward 的计算量。

**(d)** 在单张 H100（495 TeaFLOP/s，50% MFU）上训练 GPT-2 XL 400K 步（batch_size=1024）需要多少小时？

> **回答**：GPT-2 XL 单样本 forward 约为 $3.51\times10^{12}$ FLOPs；一次训练 step 近似为 forward + backward，其中 backward 按题目假设为 $2\times$ forward，因此每 step 约为
>
> $$
> 3 \times 1024 \times 3.51\times10^{12}
> \approx 1.08\times10^{16}\text{ FLOPs}.
> $$
>
> H100 在 50% MFU 下有效吞吐为 $0.5\times495=247.5$ TFLOP/s。训练 400K steps 需要约
>
> $$
> \frac{400000 \times 1.08\times10^{16}}{247.5\times10^{12}}
> \approx 1.74\times10^7\text{ seconds}
> \approx 4836\text{ hours}
> \approx 202\text{ days}.
> $$
>
> AdamW optimizer 本身的 FLOPs 相比 forward/backward 很小，对总训练时间影响可以忽略。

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

**中文作答**：

我实现了基于本地文件的实验追踪基础设施。训练入口是 `train_lm.py`。每次运行会创建一个 run 目录，默认路径为 `runs/<run_name>/`，其中保存：

- `config.json`：本次实验的模型、优化器、数据路径、随机种子、设备等配置。
- `metrics.csv`：按训练步数记录 train/validation loss、learning rate 和 wall-clock seconds。
- `checkpoints/`：周期性保存的模型与优化器 checkpoint，可用于恢复训练。

这个设计满足 7.1 的要求：loss 曲线可以同时以 gradient step 和 wall-clock time 为横轴绘制；实验配置和输出文件也能一一对应，方便后续学习率扫描、batch size 实验和 ablation 复现。

实验日志文档见 `experiment_log.md`。后续 Section 7 的每个实验都会在该文档中记录 run name、命令、关键变量、metrics 文件、最终验证 loss 和结论。

**English answer**:

I implemented local experiment tracking in `train_lm.py`. Each training run creates a run directory, by default `runs/<run_name>/`, containing:

- `config.json`: model, optimizer, dataset, seed, and device configuration.
- `metrics.csv`: train/validation loss, learning rate, gradient step, and wall-clock seconds.
- `checkpoints/`: periodic model and optimizer checkpoints for resuming training.

This satisfies the Section 7.1 requirement because every loss curve can be plotted against both gradient steps and wall-clock time, while the corresponding configuration and checkpoints are kept with the run. The experiment log document is `experiment_log.md`, which will track all later Section 7 experiments.

Example command:

```bash
BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh final
```

---

### 📝 Problem `learning_rate` — 调优学习率（3 分）

**(a)** 对 TinyStories 进行学习率超参数扫描，报告最终损失。

> **搜索策略**：
>
> 使用低资源设置在 M3 Apple Silicon 上训练 TinyStories：`batch_size=32`，`context_length=256`，`num_steps=5000`，总 token 数约为 $32 \times 5000 \times 256 = 40,960,000$。固定模型结构为 `vocab_size=10000, d_model=512, d_ff=1344, num_layers=4, num_heads=16, rope_theta=10000`。训练设备使用 `mps`，并启用 `torch.compile(..., backend="aot_eager")`。不设置 `torch.set_float32_matmul_precision("high")`，因为该选项不适合 MPS。
>
> 调参前先遵循 7.2.3 的调试建议：对一个固定 minibatch 做 overfit 测试，检查关键 activation shape、activation norm、parameter norm 和 gradient norm。如果实现正确，固定 batch 的训练 loss 应该稳定下降。该步骤通过后，再进入学习率扫描。
>
> 调参流程分三阶段：先做单 minibatch overfit；再用 1000-step short sweep 扫描学习率 `1e-4, 3e-4, 1e-3, 3e-3, 1e-2`，根据验证 loss 和是否发散选出候选；最后用最佳学习率跑 5000-step 正式低资源训练。
>
> 实验命令见 `scripts/run_tinystories_7_2.sh`：
>
> ```bash
> ./scripts/run_tinystories_7_2.sh tokenize
> ./scripts/run_tinystories_7_2.sh overfit
> ./scripts/run_tinystories_7_2.sh lr-sweep
> BEST_LR=3e-3 ./scripts/run_tinystories_7_2.sh final
> ```
>
> 每个 run 的配置、loss 曲线和 checkpoint 会保存到 `runs/<run_name>/`。
>
> **学习率扫描结果**（附学习曲线）：
>
> | learning rate | run | final validation loss | observation |
> | --- | --- | --- | --- |
> | `1e-4` | `runs/tinystories_m3_lr_1e-4_1000steps/metrics.csv` | `3.054` | Stable but too slow |
> | `3e-4` | `runs/tinystories_m3_lr_3e-4_1000steps/metrics.csv` | `2.581` | Stable, slower than larger learning rates |
> | `1e-3` | `runs/tinystories_m3_lr_1e-3_1000steps/metrics.csv` | `2.192` | Stable and strong |
> | `3e-3` | `runs/tinystories_m3_lr_3e-3_1000steps/metrics.csv` | `2.141` | Best short-sweep result |
> | `1e-2` | `runs/tinystories_m3_lr_1e-2_1000steps/metrics.csv` | `2.776` | Stable but worse; likely above the useful range |
> | `1e-1` | `runs/tinystories_m3_lr_1e-1_edge_200steps/metrics.csv` | `4.873` | Edge check with shorter warmup; unstable early and much worse |
> | `1e0` | `runs/tinystories_m3_lr_1e0_edge_100steps/metrics.csv` | `38.648` | Far beyond stability; loss explodes to hundreds |
>
> Based on the 1000-step sweep, I selected `3e-3` as the best learning rate and trained the low-resource TinyStories run for 5000 steps. The final run `runs/tinystories_m3_final_lr_3e-3/metrics.csv` reached train loss `1.765`, validation loss `1.858`, and perplexity `exp(1.858) ≈ 6.41` in about `31.9` minutes on M3/MPS.

**(b)** 分析学习率发散点与最佳学习率的关系（"edge of stability"）。

> **分析**：
>
> 在原始 1000-step sweep 中，`3e-3` 是最佳学习率，`1e-2` 仍然没有 NaN，但 validation loss 从 `2.141` 退化到 `2.776`，说明它已经超过了有用的学习率范围。为了观察稳定边界，我额外短跑了两个更大的学习率，并把 warmup 缩短到 20 或 10 steps，避免短实验还没到达目标学习率。
>
> `lr=1e-1` 在早期明显不稳定：step 20 的 validation loss 达到 `15.876`，虽然后续随着 cosine decay 降低学习率而恢复到 `4.873`，但仍远差于正常 sweep。`lr=1e0` 则越过稳定边界很多：validation loss 在 step 40 达到 `426.974`，最终仍有 `38.648`，属于实际意义上的发散训练。
>
> 因此，这组实验支持 “edge of stability” 的经验规律：最好的学习率通常接近但低于不稳定边界。对当前 M3/TinyStories 设置，`3e-3` 位于稳定且有效的区域；`1e-2` 已经偏高但还未完全崩溃；`1e-1` 进入明显不稳定区；`1e0` 则严重发散。

---

### 📝 Problem `batch_size_experiment` — Batch Size 实验（1 分）

从 batch size=1 到 GPU 内存上限，尝试多个 batch size（包含典型值 64、128）。

> **结果**（附学习曲线）：
>
> 这组实验固定 `context_length=256`、训练 `1000` steps，并使用 `lr=3e-4`。注意：这是一次 batch size 趋势实验，不是最终最佳学习率 `3e-3` 下的完整重训。
>
> | batch size | run | final validation loss | tokens / step | elapsed | tokens/sec | observation |
> | --- | --- | --- | --- | --- | --- | --- |
> | `1` | `runs/tinystories_m3_bs_1_1000steps/metrics.csv` | `3.555` | 256 | `21.0s` | `12.2k` | Fast per step, but very few tokens and worst validation loss |
> | `8` | `runs/tinystories_m3_bs_8_1000steps/metrics.csv` | `3.004` | 2048 | `80.0s` | `25.6k` | Best throughput in this sweep, but still undertrained |
> | `32` | `runs/tinystories_m3_bs_32_1000steps/metrics.csv` | `2.581` | 8192 | `417.8s` | `19.6k` | Low-resource default; balanced but slower than bs=8 by throughput |
> | `64` | `runs/tinystories_m3_bs_64_1000steps/metrics.csv` | `2.439` | 16384 | `838.5s` | `19.5k` | Better validation loss because it processes more tokens |
> | `128` | `runs/tinystories_m3_bs_128_1000steps/metrics.csv` | `2.332` | 32768 | `1724.9s` | `19.0k` | Best validation loss in this fixed-step sweep, but most expensive |
>
> **讨论**：
>
> 在固定 step 数下，batch size 越大，每一步看到的 token 越多，所以 validation loss 更低并不奇怪：`batch_size=128` 实际处理了 `32.8M` tokens，而 `batch_size=1` 只处理了 `0.256M` tokens。因此，loss-vs-step 会偏向大 batch；更公平的比较还应看 loss-vs-wall-clock-time 或 loss-vs-total-tokens。
>
> 这次 M3/MPS 结果显示，`batch_size=8` 的 tokens/sec 最高，说明非常大的 batch 不一定带来更高吞吐；从 `32` 到 `128`，每步耗时几乎随 batch size 线性增长。另一方面，大 batch 的梯度噪声更小、每 step 训练信号更充分，所以 fixed-step validation loss 更好。实际训练中我选择 `batch_size=32` 作为低资源折中：它符合课程建议的 `32 × 5000 × 256 ≈ 40M` tokens 设置，显存压力适中，总训练时间也可接受。

---

### 📝 Problem `generate` — 生成文本（1 分）

使用训练好的 TinyStories 模型生成至少 256 tokens 的文本。

> **生成文本**：
>
> 使用 `generate_text.py` 从最佳 TinyStories checkpoint 生成：
>
> ```bash
> uv run python generate_text.py \
>   --checkpoint runs/tinystories_m3_final_lr_3e-3/checkpoints/final.pt \
>   --config runs/tinystories_m3_final_lr_3e-3/config.json \
>   --vocab cs336_basics/tinyStory_trained_tokenizers/vocab.json \
>   --merges cs336_basics/tinyStory_trained_tokenizers/merges.json \
>   --prompt "Once upon a time" \
>   --max-new-tokens 256 \
>   --temperature 0.8 \
>   --top-p 0.95
> ```
>
> 生成结果：
>
> ```text
> Once upon a time, there was a little girl named Lily. She had a special toy bear that she loved very much. One day, she wanted to have a big party for her birthday. Lily's birthday was full of presents, she was so happy.
> Lily's friends saw her and wanted to join them. They all took out a toy from her friend, a little bird named Tom. Tom was a shy boy who lived in a little cage. Lily and Tom decided to have a race to see who could fly the highest.
> The next day, Lily and Tom went to the park. They saw a big tree with lots of colors. The whole house was filled with blue birds. Lily and Tom laughed and clapped. They had so much fun together.
> <|endoftext|>
> ```
>
> **流畅度评价**：
>
> 该输出整体符合 TinyStories 的儿童故事风格：句子基本通顺，有主角 Lily、玩具、朋友、公园等简单情节，并能生成 `<|endoftext|>` 自然结束。缺点是局部语义仍有跳跃，例如 toy bear、bird named Tom、shy boy in a cage、fly race 之间的关系不完全一致，说明 40M-token 低资源训练已经学到基本语言和风格，但还没有完全稳定的长程叙事一致性。
>
> **影响输出质量的因素**（至少两点）：
>
> 1. 训练质量：validation loss 越低，模型通常越能生成连贯故事；训练 token 数、学习率、batch size 和模型容量都会影响 loss。
> 2. 解码参数：temperature 越高越随机，可能更有变化但更容易胡言乱语；top-p 越低越保守，可能更稳定但更重复。
> 3. Prompt：更贴近 TinyStories 风格的 prompt 通常能引导模型生成更合理的儿童故事。

---

### 📝 Problem `layer_norm_ablation` — 去除 RMSNorm 实验（1 分）

去除 Transformer 中所有 RMSNorm 后重新训练：

> **状态**：待实验。本 repo 当前完成到 TinyStories baseline、learning-rate sweep、batch-size sweep 和 generation；该 ablation 尚未实际运行。
>
> **实验设置模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | baseline run | `runs/tinystories_m3_final_lr_3e-3/metrics.csv` |
> | ablation run | `runs/<no_rmsnorm_run_name>/metrics.csv` |
> | model change | remove all RMSNorm layers |
> | dataset | TinyStories |
> | batch size / context length | `32 / 256` |
> | learning rate | first try `3e-3`; if unstable, try `1e-3` or lower |
> | final train loss | TODO |
> | final validation loss | TODO |
> | stability observation | TODO |
>
> **原始最优学习率下的结果**：TODO，填入 loss-vs-step 和 loss-vs-wall-clock 曲线。
>
> **降低学习率后是否能稳定训练**：TODO，如果 `3e-3` 发散或震荡，降低学习率后重跑并记录是否恢复稳定。
>
> **总结 RMSNorm 的影响**：RMSNorm 通常有助于稳定激活尺度和梯度流。去掉 RMSNorm 后，预期训练会更容易不稳定，或者需要更小学习率才能正常下降。

---

### 📝 Problem `pre_norm_ablation` — Post-Norm 实验（1 分）

将 Pre-norm 改为 Post-norm 后重新训练：

> **状态**：待实验。
>
> **实验设置模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | baseline | Pre-norm TransformerBlock |
> | ablation | Post-norm TransformerBlock |
> | code change | move RMSNorm after each residual addition |
> | run path | `runs/<post_norm_run_name>/metrics.csv` |
> | final validation loss | TODO |
> | stability observation | TODO |
>
> **学习曲线对比**：TODO，比较 baseline 与 post-norm 的 train/val loss。Post-norm 在较深 Transformer 中常比 pre-norm 更难优化，因为梯度需要穿过更多残差后的归一化结构；本作业的小模型可能不会完全崩，但预期稳定性和最终 loss 会变差。

---

### 📝 Problem `no_pos_emb` — NoPE 实验（1 分）

去除 RoPE 位置编码（NoPE），对比 RoPE 和 NoPE 的性能：

> **状态**：待实验。
>
> **实验设置模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | baseline | causal self-attention with RoPE |
> | ablation | causal self-attention without RoPE |
> | run path | `runs/<nope_run_name>/metrics.csv` |
> | final validation loss | TODO |
> | generated text quality | TODO |
>
> **学习曲线对比**：TODO。NoPE 去掉显式位置信息后，模型仍能利用因果 mask 和上下文内容学习一部分局部统计，但区分 token 的绝对/相对位置会更困难；预期 validation loss 和长程一致性会差于 RoPE baseline。

---

### 📝 Problem `swiglu_ablation` — SwiGLU vs. SiLU 实验（1 分）

对比 SwiGLU FFN 和 SiLU FFN（$d_{ff} = 4 \times d_{model}$，参数量对齐）：

> **状态**：待实验。
>
> **实验设置模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | baseline | SwiGLU FFN with three matrices |
> | ablation | SiLU FFN with two matrices, $d_{ff}=4d_{model}$ |
> | run path | `runs/<silu_ffn_run_name>/metrics.csv` |
> | final validation loss | TODO |
> | parameter count comparison | TODO |
>
> **学习曲线对比**：TODO。
>
> **讨论**：SwiGLU 使用门控结构 $\text{SiLU}(W_1x)\odot W_3x$，表达能力通常强于普通两层 SiLU FFN。为了让参数量接近，普通 SiLU FFN 使用更大的 hidden dimension $4d_{model}$。实验应比较在相近参数预算下，门控结构是否带来更低 validation loss。

---

### 📝 Problem `main_experiment` — OpenWebText 实验（2 分）

在 OpenWebText 上训练，与 TinyStories 对比：

> **状态**：待实验。当前仓库已有 OWT tokenizer 和训练入口，但还没有完成 OWT LM 训练 run。
>
> **实验设置模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | tokenizer | `cs336_basics/trained_tokenizers/owt_vocab.json`, `owt_merges.json` |
> | train tokens | TODO |
> | validation tokens | TODO |
> | model config | same as TinyStories baseline unless changed |
> | run path | `runs/<owt_run_name>/metrics.csv` |
> | final validation loss | TODO |
> | generated text prompt | TODO |
>
> **学习曲线**：TODO，记录 train/validation loss vs step 和 vs wall-clock time。
>
> **与 TinyStories 的 loss 差异及解读**：OWT 是更复杂、更长尾、更噪声的 web text；同样模型和 compute budget 下，validation loss 通常会高于 TinyStories。TinyStories 的低 loss 不代表模型具备通用语言能力，只说明它很好地拟合了简单儿童故事分布。
>
> **生成文本样例及流畅度分析**：TODO。预期 OWT 生成会比 TinyStories 更不稳定，因为数据分布更复杂，而且相同训练预算不足以学到足够广泛的网页语言模式。

---

### 📝 Problem `leaderboard` — Leaderboard（6 分）

在 OpenWebText 上训练，45 分钟内（B200）最小化验证 loss，目标超过 5.0 baseline。

> **状态**：待实验 / optional。该题依赖更完整的 OWT 训练和调参预算，当前 M3/MPS 本地低资源实验尚未覆盖。
>
> **实验记录模板**：
>
> | 字段 | 待填内容 |
> |---|---|
> | hardware | TODO |
> | wall-clock budget | `<=45 min` |
> | model config | TODO |
> | optimizer config | TODO |
> | tokenizer | TODO |
> | final validation loss | TODO |
> | best checkpoint | TODO |
>
> **最终验证 loss**：TODO。
>
> **学习曲线**（x 轴为 wall-clock 时间，≤45 分钟）：TODO。
>
> **做了哪些改进**：TODO。可以记录 tokenizer choice、batch size、learning rate、warmup、weight decay、model depth/width、context length、compile/backend、gradient clipping 等改动。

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
