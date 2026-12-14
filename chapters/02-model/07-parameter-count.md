# 参数量与计算量：26M 是怎么数出来的

前面六节把 MiniMind 的每个部件拆开看过。这一节把这些部件重新加回去，数出「约 26M 参数」这个反复出现的数字到底由哪些层构成，再顺着同一个账本算单 token 的计算量。数一遍之后，读到「MoE 总参 145M、激活 92M」「Base 是 104M」时，这些数字从哪来一目了然，改配置也能自己算出新规模。

源码：`model/model_minimind.py`，`MiniMindConfig` 的默认值 + `FeedForward.__init__` 里 `intermediate_size` 的推导。

## 先列出每一层有什么参数

默认配置（`hidden_size=512`、`num_hidden_layers=8`、`num_attention_heads=8`、`num_key_value_heads=2`、`vocab_size=6400`）下，一个 block 里有这些可训练参数：

| 部件 | 形状 | 参数数 | 说明 |
|---|---|---:|---|
| `q_proj` | `[8×64, 512]` → `[512, 512]` | 262,144 | Q 头数是 8，`head_dim = 512/8 = 64` |
| `k_proj` | `[2×64, 512]` → `[128, 512]` | 65,536 | KV 头只有 2 个，GQA |
| `v_proj` | `[2×64, 512]` → `[128, 512]` | 65,536 | 同上 |
| `o_proj` | `[512, 8×64]` → `[512, 512]` | 262,144 | 拼回 hidden_size |
| `gate_proj` | `[1408, 512]` | 720,896 | SwiGLU 三门之一 |
| `up_proj` | `[1408, 512]` | 720,896 | |
| `down_proj` | `[512, 1408]` | 720,896 | |
| `input_layernorm.weight` | `[512]` | 512 | |
| `post_attention_layernorm.weight` | `[512]` | 512 | |
| **每层合计** | | **2,819,072** | |

三处需要说明：

**`intermediate_size` 不是拍出来的。** `FeedForward.__init__` 里是

```python
intermediate_size = int(config.hidden_size * 8 / 3)
config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)  # 对齐到 64 的倍数
```

`512 × 8/3 = 1365.33` 取整 1365，再向上对齐到 64 的倍数得 **1408**。`8/3` 这个系数是 SwiGLU 的常见取法：单门 FFN 是两矩阵 `h → 4h → h`，参数 `8h²`；SwiGLU 有三个矩阵 `h → I → h`，参数 `3hI`。令 `3hI = 8h²` 得 `I = 8h/3`，于是「多一个门控投影」不额外增加参数预算。对齐 64 是为了让矩阵乘在硬件上走规整的 tile。

**所有 Linear 都 `bias=False`。** 源码里 `q_proj` / `k_proj` / `v_proj` / `o_proj` 和三个 FFN 投影都没有 bias，所以上表只算 `out × in`。如果换成带 bias 的写法，每层还要多 `512×4 + 1408×2 + 512` 个参数。

**RMSNorm 只有一个 `weight`。** 没有 bias、没有 `γ/β` 两个参数，每层两个 norm 就是 `2 × 512`。

## 加回去：8 层 + 词表

```text
embed_tokens   [6400, 512]        3,276,800
8 × block                        22,552,576
final norm        [512]                 512
─────────────────────────────────────────
合计                             25,829,888  ≈ 25.83M
```

所以「约 26M」的 26 是四舍五入的结果，精确值是 25.83M。

参数分布值得看一眼：

| 部分 | 参数 | 占比 |
|---|---:|---:|
| `embed_tokens` | 3,276,800 | 12.7% |
| Attention（8 层） | 5,242,880 | 20.3% |
| FeedForward（8 层） | 17,301,504 | 67.0% |
| norm（8 层 × 2 + final） | 8,704 | 0.03% |

**FFN 占三分之二**，这是 Transformer 的常态：`hidden_size` 升到 `intermediate_size` 再降回来，三次投影都在 512×1408 这个量级。Attention 只占两成，因为它维持在 512×512。剩下的是 embedding——注意 `lm_head` 不单独出现，源码把它的权重和 `embed_tokens` 绑定了（[02-embedding](../01-foundations/02-embedding.md)），所以词表那 327 万参数只算一次。

这也解释了两件事：为什么小模型要压词表（6400 的词表已经占了 12.7%，换成 Qwen 的 15 万就是 7680 万，比整个模型还大）；为什么稀疏 MoE 值得做（参数几乎全在 FFN，把 FFN 换成多个专家就能只加容量不加计算）。

## 另外两个配置

`eval_llm.py` 的 `--hidden_size` 帮助文本写着三档规模。用同一个账本可以逐个验证：

| 配置 | `hidden_size` / 层数 | 结构 | 参数量 |
|---|---|---:|---:|
| Small | 512 / 8 | dense | 25.83M |
| Base | 768 / 16 | dense | 104.03M |
| MoE | 640 / 8 | 4 路由 + 1 共享专家 | 145.03M |

Base 的 `intermediate_size = 768 × 8/3 → 2048`，`head_dim = 96`，16 层。层数翻倍、宽度涨 1.5 倍，参数就翻了 4 倍——因为每层参数和 `h²` 成正比，`(768/512)² × (16/8) ≈ 2.25 × 2 = 4.5`，再叠加 FFN 占比的变化，落到 4.03 倍。

MoE 那一档要说清「总参」和「激活」的区别。`h=640` 时 `intermediate_size` 对齐后是 1728，每个专家 `3 × 640 × 1728 = 3,317,760` 参数；v2 默认 4 个路由专家 + 1 个共享专家，5 份就是 1659 万，乘以 8 层约 1.33 亿，加上 attention 和 embedding 得 **145.03M**。

激活参数则按 top-k 算。v2 默认 `num_experts_per_tok=2`，每个 token 走 2 个路由专家 + 1 个共享专家，参与前向的是 3 份 FFN，激活参数 **91.95M**。总参 145M 里真正参与计算的不到三分之二。

书里第 10 章的 MoE 实验跑的是另一套配置：MiniMind-3 的 `hidden_size=768`、8 层、4 个专家、**无共享专家**、`num_experts_per_tok=1`，记录里写的「198M 总参、64M 激活」就是它。用同一个账本验算：总参 198.42M，激活 63.92M——只有 1 份 FFN 在算，所以激活参数和 768 的 dense 版（63.91M）几乎相等。它和 v2 默认的 145M 是两个配置，别混用。

这就是 [06-moe](06-moe.md) 讲的「总容量」与「单 token 计算量」解耦：决定容量的是专家总数，决定墙钟时间的是 top-k。

## 计算量：沿同一个账本再数一遍

参数量定了，单 token 的前向 FLOPs 也就定了。矩阵乘 `[m, k] @ [k, n]` 是 `2mkn` FLOPs，所以每个参数在前向里贡献 2 FLOPs（一次乘一次加）：

```text
前向   ≈ 2 × 25.83M ≈ 51.7M FLOPs / token
训练   ≈ 6 × 25.83M ≈ 155M FLOPs / token   （反向约为前向的 2 倍）
```

`6N` 这个经验式（`N` 为参数量）就是从这里来的：前向 `2N`、反向 `4N`。

但 attention 的 `[T, T]` 分数矩阵不在这个账里。它随序列长度平方增长：

| 序列长度 | attention 核心（`QK^T` + `AV`）每层每 token | attention 线性部分每层每 token |
|---|---:|---:|
| 512 | 1.05M | 1.31M |
| 2048 | 4.19M | 1.31M |

512 长度时两者接近，2048 时 attention 核心已经是线性部分的 3 倍。这就是 [10-flash-attention](../appendix/10-flash-attention.md) 和 [17-attention-variants](../appendix/17-attention-variants.md) 存在的理由——短上下文里它不是瓶颈，长上下文里它变成主导项。

对 MiniMind 这个规模，预训练一整轮的总量也能估：训练曲线里 `max_seq_len=380`、`epochs=2`、约 797 万条样本（[10-experiments/02](../10-experiments/02-server-training-records.md) 的记录），单条 380 token 约 `6 × 25.83M × 380 ≈ 5.9×10¹⁰` FLOPs，797 万条两轮约 `9.4×10¹⁷` FLOPs。单张 A100 的 bf16 算力约 `3.1×10¹⁴` FLOPs/s，理论下限约 50 分钟；实际受 MFU、padding、IO 影响会明显更长。

## 练习

1. `hidden_size=512` 时 `intermediate_size` 为什么是 1408 而不是 1365？
2. 为什么 `lm_head` 不在参数量表里单独出现？
3. 把 `num_key_value_heads` 从 2 改成 1（MQA），每层会省多少参数？改成 8（MHA）会多多少？
4. 参数量翻 4 倍、序列长度不变时，单 token 的前向 FLOPs 大约翻几倍？如果序列长度同时从 512 涨到 2048 呢？
5. v2 的 MoE 总参 145M，为什么它的单 token 计算量只相当于 92M？如果改用 v3 的 top-1 配置会降到多少？

<details>
<summary>参考答案</summary>

1. `int(512 × 8/3) = 1365`，源码再向上对齐到 64 的倍数：`64 × ceil(1365/64) = 64 × 22 = 1408`。对齐是为了让矩阵乘的维度落在硬件友好的 tile 上。
2. 因为 `MiniMindForCausalLM.__init__` 里把 `embed_tokens.weight` 和 `lm_head.weight` 绑成同一份张量，参数只存一次。词表那 327 万同时承担输入查表和输出投影两个角色。
3. `k_proj` 和 `v_proj` 各是 `kv_heads × head_dim × hidden_size`。kv=2 时各 65,536；改成 1，各 32,768，每层省 65,536；改成 8，各 262,144，每层多 393,216。8 层分别是省 52 万、多 314 万。
4. 参数量翻 4 倍、序列长度不变，前向 FLOPs 也约翻 4 倍（`2N` 只跟参数走）。若长度同时涨到 2048，attention 核心那部分从 1.05M/层/token 涨到 4.19M，总 FLOPs 的倍数会高于 4——具体多少取决于 attention 核心在总量里的占比。
5. 因为前向只激活 3 份 FFN（top-2 路由 + 1 共享）：`3 × 3,317,760 × 8 ≈ 79.6M`，加上 attention、embedding 和 gate，激活参数 91.95M。总参 145M 决定容量，激活的那部分才决定单 token 的计算量与显存。换成 v3 的 top-1 无共享配置，只有 1 份 FFN 参与，激活降到 63.92M——总参反倒涨到 198.42M。
</details>
