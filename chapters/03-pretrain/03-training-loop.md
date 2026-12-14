# Pretrain 主循环

`trainer/train_pretrain.py` 是整个项目最基础的训练入口。后面的 SFT、DPO、PPO/GRPO 目标函数各异，但这套工程骨架——解析参数、建模型和数据、跑训练循环、存 checkpoint——几乎一致。先吃透这份脚本，等于吃透项目的训练骨架。

这一节走它的整体结构，到「一步训练做了什么」为止。`loss → backward → optimizer.step` 这条更新链的数学细节集中在 [第 8 章](../08-training-mechanics/01-update-skeleton.md)；学习率调度、断点续训、混合精度、DDP 这些工程件在本节随主流程一并点到，不单独展开。

## 脚本分两块

- `train_epoch(...)`：单个 epoch 内的 step 级训练。
- `if __name__ == "__main__":`：训练前准备、状态恢复、组织 epoch 循环。

建议先看 `main` 搭起整体，再看 `train_epoch` 看每步更新。

## main：训练前怎么搭起来

按执行顺序：

1. 初始化分布式环境 + 随机种子（`init_distributed_mode`、`setup_seed(42)`）。
2. 构造 `MiniMindConfig`，按 `from_resume` 检查是否有 checkpoint。
3. 设混合精度上下文 `autocast_ctx` 和 `GradScaler`。
4. （可选）初始化 wandb / swanlab 日志。
5. 建五大对象：`model, tokenizer = init_model(...)`、`PretrainDataset`、`GradScaler`、`AdamW`。
6. 若有 checkpoint，恢复 model / optimizer / scaler / epoch / step——**恢复的是完整训练现场，不只是参数**（AdamW 的一二阶动量、scaler 比例都要恢复，否则训练动力学会变）。
7. 分布式时用 `DistributedDataParallel` 包模型。
8. 进入 epoch 循环，调用 `train_epoch`。

注意区分两种「加载」：`from_weight` 是从已有参数出发训练，`from_resume` 是恢复训练现场（参数 + 优化器 + scaler + 进度）。

## train_epoch：一步训练做什么

核心循环：

```python
for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    input_ids = input_ids.to(args.device)          # 1. 数据搬到 GPU
    labels = labels.to(args.device)
    lr = get_lr(epoch * iters + step, ...)          # 2. 按进度算学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr                      #    手动写进 optimizer

    with autocast_ctx:                              # 3. 混合精度前向
        res = model(input_ids, labels=labels)
        loss = res.loss + res.aux_loss              #    主损失 + MoE 辅助损失
        loss = loss / args.accumulation_steps       #    梯度累积：按步数缩放

    scaler.scale(loss).backward()                   # 4. 反向，累积梯度

    if (step + 1) % args.accumulation_steps == 0:   # 5. 每 accumulation_steps 步更新一次
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    # 6. 定期日志、保存
```

八件事：取 batch → 搬 GPU → 算 lr → autocast 前向 → `loss/accumulation_steps` → backward 累积 → 满足条件才 step → 日志和保存。

日志一般会把语言模型主 `loss` 和 MoE 的 `aux_loss`、当前 `lr` 分开记，而不是只记相加后的总数：训练出问题时，拆开看是主任务 loss 在抖、还是 aux 路由在抖、还是 lr 调度阶段的正常波动，比盯一个总数更容易定位问题出在哪。

注意「数据构造」和「数据搬运」是两件事：`PretrainDataset` 在 CPU 侧把文本变张量（[01-data-and-labels](01-data-and-labels.md)），训练循环每步再 `.to(device)` 搬上 GPU。学习率也不是优化器自动调的，是脚本每步用 `get_lr` 算好手动写进 `param_groups`（`get_lr` 的 cosine 调度见 [08-training-mechanics/05-optimizer](../08-training-mechanics/05-optimizer-adamw-scheduler.md)）。

## 关键默认值（核对自源码 argparse）

| 参数 | 默认 | 含义 |
|---|---|---|
| `epochs` | 1 | 训练轮数（zero 模型 1 轮，充分训练 2–6 轮） |
| `batch_size` | 32 | 每批样本数 |
| `learning_rate` | 5e-4 | AdamW 初始 lr |
| `accumulation_steps` | 8 | 累积 8 步更新一次 |
| `grad_clip` | 1.0 | 梯度裁剪阈值 |
| `max_seq_len` | 340 | 单样本最大 token 数 |
| `dtype` | bfloat16 | 混合精度类型 |

优化器是 `AdamW`，数据默认 `../dataset/pretrain_hq.jsonl`。

默认 `dtype=bfloat16`，但脚本里 `scaler = GradScaler(enabled=(args.dtype=='float16'))`——**只有 fp16 才真正启用梯度缩放**。fp16 动态范围窄，小梯度容易下溢成 0，需要 GradScaler 先把 loss 放大、`unscale_` 时再缩回；bf16 的指数位和 fp32 一样多、动态范围大得多，基本不下溢，所以 bf16 时 scaler 关闭、`scaler.scale/step/update` 退化成普通调用。这就是为什么用 bf16 常说「不需要 loss scaling」。

## 梯度累积：为什么除以 accumulation_steps

`loss = loss / accumulation_steps` 让累积 8 个小步的总梯度，量级接近「一个 8 倍大 batch 直接算」的梯度。不除等于人为放大梯度，容易训练不稳。于是参数不是每步更新，而是每 `accumulation_steps` 步更新一次——用小显存模拟大 batch。这条链（backward 累积 → unscale → clip → step → zero_grad）的逐环节解释在 [08-training-mechanics/01-update-skeleton](../08-training-mechanics/01-update-skeleton.md)。

> bf16、梯度累积、DDP 这几个开关，本质都是在还一本「显存账」。想看训练/推理显存各由哪几块组成、谁先爆该用什么招、以及 MiniMind 为什么用不上 ZeRO/offload/PagedAttention，见附录延伸篇 [显存账本与推理系统](../appendix/18-memory-and-serving.md)。

## 断点续训：不只是恢复权重

`lm_checkpoint` 存的东西比 `out/*.pth` 多。后者只有参数，用来做推理或下一阶段起训；前者是一份完整现场，`resume_data` 里有 `model`、`optimizer`、`epoch`、`step`、`world_size`、`wandb_id`，以及通过 `**kwargs` 传进来的 `scaler`。

为什么优化器状态必须一起恢复？AdamW 的更新量不是 `lr × grad`，而是 `lr × m̂ / (√v̂ + ε)`——`m`、`v` 是梯度的一阶、二阶矩滑动平均。这两份状态承载了过去所有 step 的梯度历史。只恢复权重、把 `m`、`v` 重置为 0，等于把「已经走了几千步的优化轨迹」退回原点：前若干步的更新方向会明显偏，loss 曲线会出现一段可见的回落或抖动。所以「续训」如果只 `load_state_dict` 了模型，那是**热启动**，不是续训。

`scaler` 也是同理。fp16 下 `GradScaler` 内部维护当前的 `scale` 值，它根据最近的溢出情况动态调整。不恢复它，缩放因子从头开始试探，最初几步可能因为 scale 过大而反复跳过更新。

`world_size` 那一段值得单独看：

```python
if saved_ws != current_ws:
    ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
```

换卡数续训时，step 数按比例换算。原因是这里的 step 实际是「DataLoader 的批次数」，换更多卡之后同一个 epoch 的批次数变少，旧 step 必须缩放才能对上新的位置。配套的 `SkipBatchSampler` 负责把前 `step` 个 batch 跳过去——数据本身由 `setup_seed(42 + epoch)` 加 `torch.randperm` 重生，所以只要 seed 和 epoch 一致、跳过相同的 batch 数，看到的就是同一批数据。

不过这里有个隐含前提：它假设**显存里跑得动的 batch 数不变，只是每卡分到的数据变少**。如果换卡之后同时改了 `batch_size`，这个换算就不准了——它是按 world_size 线性缩放的近似，不是严格等价。

## 容灾：为什么训练脚本都在存 checkpoint

上面这套机制的直接用途不是「训练中断后接着跑」这么简单，而是让长训练的**成本可预期**。一次预训练跑几天，中间可能遇到节点掉线、驱动崩溃、被抢占。如果没有 checkpoint，任何一次中断都意味着从第 0 步重来。

所以长训练工程上关心三个量：存得多频繁（`save_interval`）、存得多快、恢复要多准。三者互相拉扯——存得越频繁，中断损失越小，但 I/O 开销越大，而且 checkpoint 本身可能就有几个 GB 到几十 GB（MiniMind 的 26M 模型 resume 快照约 619M，见 [10-experiments/02](../10-experiments/02-server-training-records.md)，大头是优化器状态）。

MiniMind 的做法是「先写临时文件、再原子替换」：

```python
ckp_tmp = ckp_path + '.tmp'
torch.save(state_dict, ckp_tmp)
os.replace(ckp_tmp, ckp_path)
```

`os.replace` 在同一文件系统内是原子操作。如果在 `torch.save` 写到一半时进程被杀，留下的只是一个损坏的 `.tmp`，原有 checkpoint 完好。少了这一步，一次恰好在保存时发生的崩溃就能把唯一的存档写坏。

还有一处只有主进程写入——`if step % args.save_interval == 0 and is_main_process()`。其他 rank 不写盘，避免 N 张卡同时写同一个文件。

真正的大规模训练还要再往前一步：多卡训练时每张卡的优化器状态是分片的（ZeRO），checkpoint 需要把所有分片聚合起来；恢复时要按新的分片方式重新切分。这是「弹性训练」要解决的问题——卡数可以在训练中途变化。MiniMind 的 `world_size` 换算只覆盖了最轻的那一档。

## 保存

每 `save_interval` 步、且是主进程时：把权重 `.half()` 存成 `out/pretrain_512.pth`，同时用 `lm_checkpoint` 存一份完整续训快照到 `checkpoints/`。保存前先 `raw_model = model.module`（拆 DDP 包装）再 `getattr(raw_model, '_orig_mod', raw_model)`（拆 `torch.compile` 包装），拿到原始模型再 `state_dict()`。

## 练习

1. `train_pretrain.py` 分哪两块？建议的阅读顺序是什么？
2. `from_weight` 和 `from_resume` 有什么区别？为什么续训要恢复优化器和 scaler 状态？
3. `train_epoch` 一步里，参数是每步都更新吗？由哪行控制？
4. 数据是在哪里变成张量、又在哪里搬上 GPU 的？
5. 续训时只恢复模型权重、不恢复优化器状态，会发生什么？为什么这是「热启动」而不是续训？
6. `world_size` 换算那行在什么情况下不准？
7. checkpoint 为什么要先写 `.tmp` 再 `os.replace`？

<details>
<summary>参考答案</summary>

1. `train_epoch`（step 级训练）和 `main`（准备 + epoch 循环）；建议先看 `main` 搭起整体，再看 `train_epoch` 看每步更新。
2. `from_weight` 从已有参数出发训练；`from_resume` 恢复完整训练现场（参数 + 优化器 + scaler + epoch/step）。AdamW 维护一二阶动量、scaler 维护缩放比例，不恢复它们训练动力学会变。
3. 不是。`if (step + 1) % args.accumulation_steps == 0:` 控制每累积 8 步才 `scaler.step` 更新一次。
4. `PretrainDataset` 在 CPU 侧把文本编码成张量；训练循环里 `input_ids.to(args.device)` 每步把当前 batch 搬上 GPU。
5. AdamW 的更新量依赖 `m`、`v` 两份矩估计，它们承载了过去所有 step 的梯度历史。重置为 0 相当于让优化器从零开始估计，前若干步的更新方向和幅度都会偏，loss 会出现一段回落或抖动。只恢复权重是「权重热启动、优化轨迹重启」，和从断点继续不是一回事。
6. 它按 `step × saved_ws / current_ws` 线性缩放，前提是每卡的 batch 配置不变、只是卡数变了。如果换卡时同时改了 `batch_size` 或 `max_seq_len`，每个 epoch 的批次数不再与 world_size 成反比，这个换算就偏了。
7. `os.replace` 在同一文件系统内是原子操作：要么旧文件完好，要么新文件完整。直接 `torch.save` 到目标路径时，进程如果恰好在写盘途中被杀，留下的就是半个损坏文件，而它已经覆盖了唯一的存档。
</details>
