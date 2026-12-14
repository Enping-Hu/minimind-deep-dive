# 延伸：分布式训练——DDP 之外的四种切法

MiniMind 的训练脚本里只有一种并行：`DistributedDataParallel`（`train_pretrain.py`）。26M 的模型，单卡放得下、算得动，DDP 就够用。可一旦把规模放大三个数量级，显存和带宽会分别从不同方向卡住你，那时候要动的就不只是「多复制几份模型」，而是**沿着参数、层、序列三个方向切**。

这一篇从 MiniMind 那几行 DDP 代码出发，把这几种切法讲清楚：数据并行在同步什么、张量并行切的是矩阵的哪一维、流水并行为什么会有空泡、ZeRO 和 FSDP 又是在省什么。它是 [18 · 显存账本](18-memory-and-serving.md) 的续篇——那一篇讲「每块账有多大」，这一篇讲「分不过来时怎么切」。

一句话主线：**所有并行都是在切「同一份模型」，区别只在切哪一维——切 batch 是数据并行，切矩阵是张量并行，切层是流水并行，切参数副本是 ZeRO。**

## MiniMind 里的 DDP 做了三件事

先看源码。`init_distributed_mode` 用 `torchrun` 注入的环境变量判断要不要初始化进程组：

```python
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank
```

然后包一层 DDP：

```python
if dist.is_initialized():
    model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
    model = DistributedDataParallel(model, device_ids=[local_rank])
```

三行代码对应三个必须做的动作。

**一、每张卡拿到不同的 batch。** `DistributedSampler(train_ds)` 把数据集按 rank 切开，每个 epoch 前 `set_epoch(epoch)` 重新打乱。少了这一步，所有卡会喂同一批数据，DDP 把 N 份相同的梯度求平均，等于单卡训练跑 N 遍。

**二、反向时同步梯度。** DDP 在 `forward` 时给每个参数挂一个 all-reduce 钩子，`backward` 算完某个参数的梯度就立刻发起通信，和后面的反向计算重叠。这一步不需要用户写代码，但有一个前提：**梯度必须经过 `DDP.forward`**。这一点下面单独说。

**三、告诉 DDP 哪些 buffer 不用同步。** `freqs_cos` / `freqs_sin` 是 RoPE 的预计算表，`register_buffer(..., persistent=False)` 注册的，每张卡上都由同一份配置算出、字节级相同。DDP 默认会把所有 buffer 在 forward 前广播一遍，对 32K 长度的表来说是白传。把它们放进 `_ddp_params_and_buffers_to_ignore` 就是省掉这笔广播。

## 绕过 DDP.forward，梯度就不会同步

DDP 的 all-reduce 钩子是在 `DistributedDataParallel.forward()` 里挂上去的。这意味着：

```python
model = DistributedDataParallel(raw_model, ...)
model(x)            # ✅ 经过 DDP.forward，钩子已挂，backward 会 all-reduce
model.module(x)     # ❌ 绕过了包装层，backward 只算本地梯度
```

第二种写法不会报错，也不会崩，只是**每张卡用自己的那 1/N 数据算出各自的梯度、各自更新**。各卡权重逐渐分叉，而只有 rank 0 的权重会被保存——所以现象是「多卡训练跑完了，效果约等于单卡」，没有任何报错提示。

这个坑在 MiniMind 上游 2026-09 的一次修复里被点明：`train_grpo.py`、`train_ppo.py`、`train_agent.py` 三个 RL 脚本当时都在用 `.module` 做带 loss 的 forward。监督类的脚本没这个问题，因为它们本来就调用包好的 `model(...)`。修复就是把这几处改回 `model(...)`，而在 `no_grad` 场景（rollout 生成、保存权重）继续用 `.module`——那些地方不需要梯度和钩子。

判断标准很简单：**这次 forward 之后要不要 `backward`？要，就必须经过 DDP 包装层。**

## 数据并行省不掉的那一份

DDP 的代价很直白：每张卡存一份完整模型，包括参数、梯度、优化器状态。8 卡就意味着 8 份 Adam 的一阶矩、二阶矩和 fp32 master weight。

按 [18 · 显存账本](18-memory-and-serving.md) 的账，一个参数量为 $\Psi$ 的模型训练时大约需要 $16\Psi$ 字节（bf16 参数与梯度 + fp32 主权重 + 两份 fp32 矩）。DDP 把这 $16\Psi$ **逐卡复制**，只把 batch 摊开。所以数据并行的上限不是显存总量，而是**单卡能不能装下一份**。

装不下时，切的方向就不一样了。下面三种是往模型内部切。

## 张量并行：切矩阵的哪一维

一层 FFN 的第一个投影是 `[h, 4h]` 的矩阵。张量并行（TP）把它拆成两半，两张卡各拿 `[h, 2h]`，各自算一半输出，再拼起来。

关键在**选哪一维切**。以 `Y = XW` 为例，若 $W$ 按列切成 $[W_1, W_2]$：

$$Y = X[W_1, W_2] = [XW_1, XW_2]$$

两张卡各自算一半输出列，**不需要任何通信**——这是 Megatron-LM 的第一个观察。若按行切，$W = [W_1; W_2]$，则 $Y = X_1W_1 + X_2W_2$，两张卡各算一个部分和，最后要一次 all-reduce 求和。

所以标准做法是按「列切 → 列切 → 行切」串起来：

```text
FFN:  X → gate/up_proj（列切，两卡各算一半中间维，无通信）
        → 逐元素激活 → 逐元素相乘（仍无通信）
        → down_proj（行切，两卡各算部分和）
        → all-reduce 求和
```

一整层只需**一次** all-reduce，而不是每个矩阵一次。Attention 那边同理：Q/K/V 按 head 切（天然可切），输出投影按行切再 all-reduce。

代价是通信频繁——每层至少一次，且是延迟敏感的 all-reduce。所以张量并行通常只在**单机内**用，走 NVLink；跨机带宽撑不住。

## 流水并行：切层，以及切出来的空泡

流水并行（PP）把模型的层切成几段，第 1 段在卡 0、第 2 段在卡 1……数据像流水线一样往后传。

问题在于：第 2 段必须等第 1 段算完才能开工，而第 1 段算完第一批就要等第 2 段反向。如果只传一个 batch，同一时刻只有一张卡在算，其余全在等——这叫**流水空泡**（bubble）。

解决办法是 microbatch：把一个大 batch 切成若干小块依次灌进流水线，让各段尽量都有活干。空泡占比近似为：

$$\text{bubble} \approx \frac{p - 1}{m + p - 1}$$

$p$ 是流水段数、$m$ 是 microbatch 数。段数越多、microbatch 越少，空泡越大。所以流水并行要配合足够大的 batch 才能把效率拉回来。

显存上它省的是「每张卡只存一段的层」，通信量也小（只在段边界传激活）。代价是空泡 + 实现复杂。

## ZeRO / FSDP：切的是「每张卡都存的那份副本」

回到数据并行的痛点：$16\Psi$ 被逐卡复制。可这些副本在数学上是重复的——每张卡都需要完整参数才能前向，但它们**不需要同时持有完整的优化器状态**。

ZeRO 就是按这个思路分三档切冗余：

| 档位 | 切什么 | 每卡显存（相对 $16\Psi$） | 代价 |
|---|---|---|---|
| ZeRO-1 | 优化器状态 | 约 $4\Psi + 12\Psi/N$ | 更新时需要 all-gather |
| ZeRO-2 | + 梯度 | 约 $2\Psi + 14\Psi/N$ | 反向时梯度分片归约 |
| ZeRO-3 | + 参数本身 | 约 $16\Psi/N$ | 前向/反向都要 all-gather 参数 |

ZeRO-3 的前向是「用哪层参数、就临时 all-gather 哪层」，算完立刻释放。这让单卡只需要存 1/N 的参数，代价是通信量随层数线性增长。

FSDP（PyTorch 原生实现）思路一致，粒度上按 module 分组做 all-gather，是 ZeRO-3 的工程化版本。今天说「用 FSDP 训大模型」，默认就是指这一档。

**ZeRO 和 TP/PP 是正交的**：ZeRO 在数据并行的副本上做文章，TP/PP 在模型内部做文章。真实的大模型训练是三者叠加——比如 8 卡单机用 TP=8，跨机用 PP + ZeRO，这就是所谓的 3D 并行。

## 序列并行：切不动的维度

还有一维是「序列长度」。上下文从 8K 涨到 128K，激活值跟着线性涨，attention 的 `[T, T]` 分数矩阵按平方涨。这时参数本身放得下，但激活放不下。

序列并行（SP / context parallel）把序列维切开，每张卡负责一段 token。难点在 attention：每个位置都要看前面所有位置，切了序列就看不到别的卡上的历史。解法是环形通信（ring attention）——各卡把自己的 K/V 块依次传给下一张卡，边传边算局部的 attention 分块，最后按 online softmax 的方式合并。

这和 [10 · FlashAttention](10-flash-attention.md) 的 online softmax 是同一套数学：分块算了之后再用 rescale 合并，只是「块」从显存层级挪到了显卡之间。

## MiniMind 停在哪里，以及为什么

对 26M 的模型：

- **DDP 足够**。单卡装得下 $16\Psi \approx 0.4$ GB，8 卡并行只是为了让 batch 更大、训练更快。
- **不需要 TP**。TP 的通信开销相对模型太小，收益远不如省下的那点显存。
- **不需要 PP**。层数只有 8，切开后每段一层的计算量太小，空泡占比极高。
- **不需要 ZeRO**。它的目标是让「单卡装不下」变成「装得下」，而这里本来就装得下。

这份代码里还能看到一个没做的优化：**梯度累积期间没用 `no_sync`**。MiniMind 每个 micro-batch 都做一次 all-reduce，而梯度累积本来就不需要中途同步——把除最后一个 micro-batch 之外的 backward 包进 `model.no_sync()`，可以把累积期的通信全砍掉。`train_pretrain.py` 的循环结构改起来只是加一层上下文管理器：

```python
ctx = model.no_sync() if (step + 1) % args.accumulation_steps != 0 else nullcontext()
with ctx:
    scaler.scale(loss).backward()
```

对一个教学项目，省掉它保持了主循环的直白；规模上去之后，这就是第一批要补的优化。

## 常见误区

- **「多卡就一定更快」**——要过通信这道坎。TP 每层一次 all-reduce，跨机带宽顶不住；PP 段数一多空泡就吃掉收益。卡数上去但单卡算力利用率掉下来，是很常见的结果。
- **「DDP 写了就会自动同步」**——只有经过 `DDP.forward` 才会。`.module` 直接调用能跑通、不报错，但梯度各卡各算，静默退化。
- **「ZeRO 和张量并行是一回事」**——不。ZeRO 切的是数据并行副本的冗余，TP 切的是单个矩阵的维度。两者可叠加，解决的问题也不同。
- **「显存不够就加卡」**——先看是哪一块不够。参数放不下用 TP/PP/ZeRO-3，激活放不下用 checkpointing 或序列并行，优化器状态太重用 ZeRO-1/2。加卡只是把同一份问题复制到更多卡上。
- **「流水并行段越多越省」**——段数 $p$ 增加会同时放大空泡比例，需要更多 microbatch 去填。

## 练习

1. MiniMind 里 `_ddp_params_and_buffers_to_ignore` 为什么要把 RoPE 的频率表排除？不排除会怎样？
2. 用 `.module` 做带 loss 的 forward，训练会怎样失败？为什么没有任何报错？
3. 为什么张量并行按「列切 → 行切」能只做一次 all-reduce？如果每个矩阵都按行切会怎样？
4. 流水并行的空泡比例和什么有关？8 段、4 个 microbatch 时空泡大约占多少？
5. ZeRO-1/2/3 各自切什么？为什么 ZeRO-3 的通信量最大？
6. MiniMind 用 DDP + 梯度累积，为什么在累积期加 `no_sync` 是纯赚？它对结果有什么影响？

<details>
<summary>参考答案</summary>

1. `freqs_cos` / `freqs_sin` 是 RoPE 的预计算表，由同一份配置在各卡算出、字节级相同。DDP 默认在每次 forward 前广播所有 buffer，对 32K 长度的表是纯浪费；排除后跳过这次广播，数值结果完全不变。
2. 各卡只用自己的 1/N 数据算本地梯度并各自更新，梯度从不 all-reduce，副本逐渐分叉；只有 rank 0 的权重被保存，所以现象是「多卡跑完约等于单卡」。不报错是因为这只是一个合法的 Python 调用，DDP 的包装层被绕开了，没有任何断言会发现「你少用了我」。
3. 列切时每个卡算的是输出的一部分列，彼此独立；行切时各卡算的是同一个输出的部分和，必须相加。把列切放在前、行切放在最后，就能让整层只有最后一次求和需要通信，而不是每个矩阵一次。
4. 与段数 $p$ 和 microbatch 数 $m$ 有关，约为 $(p-1)/(m+p-1)$。$p=8$、$m=4$ 时是 $7/11 \approx 64\%$——绝大部分时间在等，说明段数太多或 microbatch 太少。
5. ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数本身。ZeRO-3 需要在前向和反向时临时 all-gather 参数、算完释放，所以通信量随层数线性增长，是三档里最大的。
6. 梯度累积的中途 micro-batch 不需要同步——最终只需一次正确求和。用 `no_sync` 跳过中间的 all-reduce，结果在数学上完全相同，省下的是通信时间和带宽。
</details>
