# Attention 主链路与张量形状

Attention 是 block 里最核心的子层，负责 token 之间的信息交互。这一节把 `Attention.forward`（`model/model_minimind.py`）从头走到尾，重点盯**张量形状**怎么变——看懂形状，就看懂了多头注意力在做什么。

RoPE 和 GQA 各有专章（[03-rope](03-rope.md)、[04-gqa](04-gqa.md)），这里只标出它们出现的位置。

全程用一组默认配置当例子：`hidden_size=512`、`num_attention_heads=8`、`num_key_value_heads=2`，于是 `head_dim = 512/8 = 64`。

## 进去和出来，形状不变

Attention 的输入 `x` 和输出都是 `[batch, seq_len, hidden_size]`，即 `[B, T, 512]`。中间为了做多头并行临时拆出更多维度，最后再拼回去。记住这个「进出同形」，中间的变形就不会乱。

另一个输入是 `position_embeddings`，即预计算好的 `(cos, sin)`，用来给 Q、K 注入 RoPE。

## 九步走完一次 attention

**1. 投影出 Q、K、V**

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
```

同一个 `x` 过三个独立线性层。注意 Q 和 K/V 的输出维度不同：`q_proj` 输出 `8×64=512`，`k_proj`/`v_proj` 只输出 `2×64=128`——因为 KV 头数更少（GQA）。直觉上 Q 是「拿着问题去匹配」，K 是「可被匹配的索引」，V 是「真正被汇聚的内容」。

**2. reshape 成多头**

```python
xq = xq.view(bsz, seq_len, self.n_local_heads,    self.head_dim)  # [B, T, 8, 64]
xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)  # [B, T, 2, 64]
xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)  # [B, T, 2, 64]
```

把那一个大向量拆成多个 head，每个 head 在自己的 64 维子空间里独立做注意力。Q 是 8 个头，K/V 是 2 个头。

**3. 给 Q、K 注入 RoPE**

```python
cos, sin = position_embeddings
xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
```

位置信息加在 **Q、K 上而不是 V 上**，因为位置要参与 `QK^T` 的匹配打分，才能影响「关注谁」。细节见 [03-rope](03-rope.md)。

**4. 拼接 KV cache**

推理时把历史 K/V 和当前 K/V 沿序列维拼接，避免每生成一个 token 都重算整段历史。训练时 `past_key_value` 为 `None`，可暂时略过，细节见 [04-inference/01-kv-cache-and-generate](../04-inference/01-kv-cache-and-generate.md)。

**5. repeat_kv + 转置**

```python
xq, xk, xv = (
    xq.transpose(1, 2),                      # [B, 8, T, 64]
    repeat_kv(xk, self.n_rep).transpose(1, 2),  # 2 头 → 复制到 8 头 → [B, 8, T, 64]
    repeat_kv(xv, self.n_rep).transpose(1, 2)   # 同上
)
```

`n_rep = 8/2 = 4`，把 2 个 KV 头复制成 8 个，对齐 Q 的头数；再转置成 `[B, heads, T, head_dim]`，方便按 head 并行算 `Q@K^T`。GQA 为什么能用更少 KV 头，见 [04-gqa](04-gqa.md)。

**6. 算 attention scores**

```python
scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
```

即经典公式 $\text{scores} = QK^\top / \sqrt{d_k}$。形状：`[B,8,T,64] @ [B,8,64,T] = [B,8,T,T]`。这个 `[T,T]` 矩阵就是每个位置对序列中每个位置的打分。除以 $\sqrt{d_k}$ 是为了让点积尺度不随 `head_dim` 增大而爆掉，softmax 才稳定。

**7. 加 causal mask**

```python
scores[:, :, :, -seq_len:] += torch.triu(
    torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
```

上三角填 `-inf`，softmax 后这些位置权重变 0，保证每个位置只能看自己和之前的 token、看不到未来。这正是 next-token prediction 训练成立的前提：预测第 `t` 个 token 时不能偷看第 `t` 个及之后的答案。

**8. softmax 再对 V 加权求和**

```python
scores = F.softmax(scores.float(), dim=-1).type_as(xq)
scores = self.attn_dropout(scores)   # 注意力权重 dropout（训练时随机丢一部分注意力连接）
output = scores @ xv          # [B,8,T,T] @ [B,8,T,64] = [B,8,T,64]
```

分数转成概率分布（softmax 同样先升 float 再转回，理由同 RMSNorm），再用这个分布对 V 加权求和。一句话：先算「该关注谁」，再把「关注到的内容」按权重汇总。softmax 后那行 `attn_dropout` 是对注意力权重做 dropout——训练时随机丢弃一部分注意力连接做正则，推理时 `nn.Dropout` 自动失效。

上游把这次升精度提前到了第 6 步的 matmul 之后，因为 `-1e9` 在 fp16 上会溢出，理由见下方源码细节第 3 点。

**9. 拼回隐藏维度**

```python
output = output.transpose(1, 2).reshape(bsz, seq_len, -1)   # [B, T, 512]
output = self.resid_dropout(self.o_proj(output))            # [B, T, 512]
```

多头结果拼回一个大向量，过 `o_proj` 融合各头信息，恢复成 `[B, T, hidden_size]`，回到 block 主链路。`o_proj` 外面再包一层 `resid_dropout`，对写回残差主干前的输出做 dropout，和 `attn_dropout` 一样只在训练时正则。两处 dropout 的比率都由 `config.dropout` 控制（MiniMind 默认 `0.0`，即默认不开）。

![Attention 前向流程](../../images/attention-forward-flow.svg)

## Flash Attention 路径

源码里还有一条更快的分支：

```python
if self.flash and (seq_len > 1) and (past_key_value is None) and ...:
    output = F.scaled_dot_product_attention(xq, xk, xv, ..., is_causal=True)
```

它和上面第 6–8 步**数学等价**，只是 PyTorch 2.0+ 提供的融合实现，更快更省显存（`is_causal=True` 内部处理因果掩码）。学原理时盯标准路径就够，不必被它分散。

> Flash 属于「同结果、更省显存往返」的一路。想看它的 IO-aware 分块 + online softmax 怎么做到等价却省显存，见附录延伸篇 [FlashAttention](../appendix/10-flash-attention.md)；序列一长、标准 attention 的平方复杂度扛不住时，业界怎么改连接与稀疏（DCA/S2/Gated/NSA/DSA），见 [Attention 变体家族](../appendix/17-attention-variants.md)。

<details>
<summary>源码细节：mask 的切片与广播、softmax 升精度</summary>

正文走通了 9 步的形状链，这里补 mask 构造的两个张量细节（贴真实片段）。

**1. causal mask 为什么是 `scores[:, :, :, -seq_len:]`**

```python
scores[:, :, :, -seq_len:] += torch.triu(
    torch.full((seq_len, seq_len), float("-inf"), device=scores.device), diagonal=1)
```

`triu(..., diagonal=1)` 取严格上三角（不含对角线），填 `-inf`：位置 `i` 不能看 `j > i`。关键是那个 `[:, :, :, -seq_len:]` 切片——只对 `scores` 最后一维的**末尾 `seq_len` 列**加掩码。训练时 `scores` 是 `[B, H, T, T]`，末 `seq_len` 列就是全部列，等于整张图加 causal mask。但在 [KV cache](../04-inference/01-kv-cache-and-generate.md) 推理时，K 维含历史 token，`scores` 的最后一维 `> seq_len`（历史 + 当前），此时只对**当前 query 对应的末尾 `seq_len` 列**加上三角——历史那些列当前 query 本就该全部能看，不掩。这个切片让同一行代码同时兼容训练（整图）和增量推理（只掩当前段）。

**2. padding mask 靠两次 unsqueeze 广播到 `[B, H, T, T]`**

```python
extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)   # [B, T] → [B, 1, 1, T]
extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
scores = scores + extended_attention_mask
```

`attention_mask` 是 `[B, T]`（1=有效 token、0=pad）。两次 `unsqueeze(1).unsqueeze(2)` 插出 head 维和 query 维，变 `[B, 1, 1, T]`，加到 `scores [B, H, T, T]` 时广播到所有 head、所有 query 行——即**每个 query 对所有 pad key 列都减 1e9**，softmax 后权重≈0。`(1.0 - mask) * -1e9`：有效位 `(1-1)*-1e9=0` 不变，pad 位 `(1-0)*-1e9=-1e9` 压没。

用 `-1e9` 而不用 `-inf`，是因为它要和 causal mask 的 `-inf` 相加：某行的可见 key 若全被 pad 掉，整行加完是有限大负数，softmax 得到均匀分布；若这一位也是 `-inf`，整行 `-inf` 做 softmax 就是 NaN。

**3. 升精度必须发生在加 mask 之前**

书里贴的这段是 v2 / v3 快照的写法——`F.softmax(scores.float(), dim=-1)`，升精度在 softmax 那一刻。上游后来把 `.float()` 往前挪到了 matmul 之后：

```python
scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
...
if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
```

差别只在时机，但决定了一段代码能不能在 fp16 下端到端跑通。`-1e9` 这个数值只在 fp32 / bf16 下安全：fp16 的最小可表示值约 `-65504`，`-1e9` 加到 fp16 的 `scores` 上会饱和成 `-inf`，前面「大负数更安全」的设计当场失效。左 padding 时某个 query 在因果范围内可见的 key 全被 pad 掉，整行 softmax 就是 NaN，下一层再通过 K/V 投影扩散到同一条序列的有效 token 上。

旧写法救不回来：溢出发生在 `scores + mask`，而 `.float()` 在它之后。挪到 matmul 后面，掩码累加和 softmax 就都在 fp32 里完成，最后 `.type_as(xq)` 转回原 dtype；fp32 / bf16 路径下这是 no-op，收益全在 fp16。

上游 2026-09 的 `[fix] float16 下 attention mask 的 -1e9 溢出成 -inf` 就是这一处。softmax 含指数和归一化，对数值精度敏感，先升 float32 再算本身和 [RMSNorm](01-block-and-rmsnorm.md) 同款，区别只在于**升精度的时机**：晚一步就来不及了。

</details>

## 练习

1. attention 进入和离开时的张量形状是什么？中间为什么要拆成多头？
2. `num_attention_heads=8`、`num_key_value_heads=2` 时，`scores` 的形状是多少？`repeat_kv` 把 K/V 从几个头扩到几个头？
3. 为什么 RoPE 加在 Q/K 上而不是 V 上？
4. causal mask 用什么方式实现？它和 next-token prediction 有什么关系？
5.（源码细节）padding mask 为什么要 `unsqueeze(1).unsqueeze(2)`？为什么它用 `-1e9` 而 causal mask 用 `-inf`？
6.（源码细节）`scores.float()` 为什么必须写在加 mask 之前？写在 softmax 里会出什么问题？

<details>
<summary>参考答案</summary>

1. 进出都是 `[batch, seq_len, hidden_size]`；中间拆多头是为了让每个 head 在不同子空间并行关注不同关系，算完再拼回。
2. `scores` 是 `[B, 8, T, T]`（按 Q 的 8 个头）；`repeat_kv` 把 K/V 从 2 个头复制成 8 个（`n_rep=4`），对齐 Q 头数。
3. 位置要参与 `QK^T` 的匹配打分才能影响「关注谁」，所以加在 Q/K 上；V 只提供被汇总的内容，不需要位置参与打分。
4. 给分数矩阵上三角加 `-inf`，softmax 后权重为 0，使每个位置只能看自己和之前的 token；这保证预测第 t 个 token 时看不到未来答案，是因果 LM 训练的前提。
5. `attention_mask` 是 `[B, T]`，两次 unsqueeze 插出 head 维和 query 维变 `[B,1,1,T]`，才能广播到 `scores [B,H,T,T]` 的所有 head/query；用 `-1e9` 是因为它要和 causal 的 `-inf` 相加，全 `-inf` 行做 softmax 是 NaN，有限大负数才能得到均匀分布。
6. fp16 能表示的最小值约 `-65504`，`-1e9` 加在 fp16 的 `scores` 上会饱和成 `-inf`。若某行可见的 key 全被 pad 掉（左 padding 必然出现），整行 softmax 变 NaN，再通过下一层 K/V 投影污染同序列的有效 token。先 `.float()` 再乘掩码，累加就在 fp32 里完成；写在 `F.softmax(scores.float())` 里时溢出已经发生过了。
</details>
