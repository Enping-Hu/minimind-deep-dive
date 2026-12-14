# Tokenizer：文本和 token id 之间的翻译

模型不直接处理文字，它处理整数。tokenizer 负责两个方向的翻译：把一段文本切成 token、映射成 token id 序列（encode），再把 id 序列还原成文本（decode）。词表（vocabulary）就是 token 和 id 的对照表。

MiniMind 自带训练好的 tokenizer，放在 `model/tokenizer.json` 和 `model/tokenizer_config.json`。`trainer/train_tokenizer.py` 是它的训练示例——源码开头就提醒：不建议重训，因为换了词表，已有权重、数据格式、推理接口全部不兼容。但读一遍训练代码，是理解 tokenizer 的最好方式。

## 6400 的词表，为什么这么小

主流模型的词表都在几万到十几万：

| Tokenizer | 词表大小 |
|---|---|
| Qwen2 | 151,643 |
| Llama 3 | 128,000 |
| Mistral | 32,000 |
| MiniMind | 6,400 |

词表大小直接决定两个层的参数量：embedding 层 `vocab_size × hidden_size`，输出层（lm_head）同样大小。对 MiniMind 这种 `hidden_size=512` 的小模型（MiniMind2-Small 约 26M 参数），6400 的词表对应 `6400 × 512 ≈ 3.3M` 参数；如果换成 Qwen2 的 15 万词表，光这一层就 7000 万以上，比整个 Small 模型还大几倍。所以小模型选小词表是合理取舍：牺牲一点编解码效率（中文分得更碎），换回参数预算。代价是 PPL 这类按 token 统计的指标在不同 tokenizer 间不可直接比，跨 tokenizer 比较时 BPB（Bits Per Byte）更可靠。

## 子词算法的另外两种：WordPiece 与 Unigram

MiniMind 用的是 BPE，但「子词」这个粒度上有三种主流算法，各自回答同一个问题：**从语料里学一套子词系统，按什么标准决定哪些片段进词表。** 三种的标准不一样，切出来的结果也就不一样。

| 算法 | 选片段的标准 | 编码时怎么切 | 代表模型 |
|---|---|---|---|
| BPE | 相邻对**出现频率**最高 | 按学到的 merge 顺序贪心合并，结果唯一 | MiniMind、GPT、LLaMA |
| WordPiece | 合并后对**语言模型似然的提升**（近似点互信息） | 贪心最长匹配，取概率最大的切法 | BERT、DistilBERT |
| Unigram | 先假设一个大词表，再**删到**最优 | 枚举所有切分，取概率最大的那条 | T5、ALBERT、mBART |

**WordPiece** 和 BPE 的骨架几乎一样：都从单字符起步、反复合并。差别只在「下一个合并谁」。BPE 看相邻对一起出现的次数，WordPiece 看合并后整句似然提升多少——把句子似然写成各子词概率的乘积，合并 $a$、$b$ 带来的收益正比于

$$\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$$

也就是两者的点互信息（PMI）。这个标准偏爱「一起出现得比偶然更多」的组合，而纯粹的频率会偏爱「A 后面本来就常跟 B」的常见搭配。编码时 WordPiece 用贪心最长匹配，BPE 用的是学到的 merge 顺序，两者的切分可能不同。

**Unigram** 走的是相反方向：先假设一个超大的候选词表，用 EM 算法在语料上估每个子词的概率，然后把「删掉它对总似然影响最小」的子词逐个删掉，直到达到目标词表大小。它是从大到小做减法，而 BPE / WordPiece 是从小到大做加法。

这个方向差异带来一个实际影响：**Unigram 天然是概率模型**，同一句话可以有多条合法切分路径，每条都有概率，编码时取概率最大的那条（维特比算法）。BPE 的切分是确定性的——merge 顺序固定，切法就唯一。对语言模型训练来说两者差别不大，但在需要「同一文本有多种合理切分」的场景（比如子词正则化做数据增强），Unigram 的多样性是优势。

**为什么 MiniMind 选 BPE。** 三个原因：`tokenizers` 库里 `models.BPE()` 的实现最快；merge 规则可以完整导出成一个合并列表，任何人拿到词表都能复现切分；和 LLaMA / GPT 这些主流模型同构，读者换个模型不用重新理解机制。词表只有 6400，三种算法在这么小的规模上切出来的结果差异远小于实现复杂度带来的差异。

## train_tokenizer.py：训一个 Byte-Level BPE 分词器

核心是 `train_tokenizer()`，用 HuggingFace `tokenizers` 库训练一个 BBPE 模型：

```python
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=6400,
    special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)
tokenizer.train_from_iterator(texts, trainer=trainer)
tokenizer.decoder = decoders.ByteLevel()
```

几个要点：

- **BPE（Byte-Pair Encoding）**：一种合并算法——从当前切分出的初始符号开始，反复把最高频的相邻符号对合并成新 token，直到词表达到 `vocab_size`。初始符号既可能是字符，也可能是其他单位；**“从字节开始”不是 BPE 算法本身的属性**。
- **ByteLevel + BBPE**：MiniMind 额外指定了 `ByteLevel` pre-tokenizer 和 decoder，并把全部 256 个字节放进 `initial_alphabet`。所以这里的实际算法是 **Byte-Level BPE（BBPE）**：初始单位是字节、合并过程也在字节符号上进行。任何 UTF-8 文本都能拆成字节序列，因此正常输入可以无损编码、不会落入 `unk`；中文等多字节字符会先拆成多个字节符号，再通过 merge 逐步合并。
- **训练语料**：`get_texts()` 从 `pretrain_hq.jsonl` 逐行读 `text` 字段（脚本里只取前 10000 行做实验）。tokenizer 的训练只需要纯文本，和模型训练是两回事。

## 三个特殊 token

训练后断言它们的 id 固定：

```python
assert tokenizer.token_to_id("<|endoftext|>") == 0
assert tokenizer.token_to_id("<|im_start|>") == 1
assert tokenizer.token_to_id("<|im_end|>")   == 2
```

写进 `tokenizer_config.json` 后，它们的角色是：

| token | id | 角色 |
|---|---|---|
| `<|endoftext|>` | 0 | `pad_token` / `unk_token` |
| `<|im_start|>` | 1 | `bos_token`（一段消息的开始） |
| `<|im_end|>` | 2 | `eos_token`（一段消息的结束） |

这套 `<|im_start|>` / `<|im_end|>` 是 ChatML 风格的对话标记。注意 `add_bos_token` 和 `add_eos_token` 都是 `False`——是否加起止符由数据构造代码显式控制（见 [03-data-format](03-data-format.md)），不由 tokenizer 自动加。

## chat_template：对话拼成一个字符串

多轮对话在喂给模型前，要先按固定模板拼成一个字符串。模板写在 `tokenizer_config.json` 的 `chat_template` 里，通过 `tokenizer.apply_chat_template(messages)` 调用。它把每条消息包成 `<|im_start|>{role}\n{content}<|im_end|>\n`。`train_tokenizer.py` 的 `eval_tokenizer()` 给了演示，三条消息拼出来是：

```text
<|im_start|>system
你是一个优秀的聊天机器人，总是给我正确的回应！<|im_end|>
<|im_start|>user
你来自哪里？<|im_end|>
<|im_start|>assistant
我来自地球<|im_end|>
```

模板还支持 tool call、以及生成时追加 `<|im_start|>assistant\n` 作为续写起点（`add_generation_prompt=True`）。这些细节在 SFT 和 RL 章节用到时再展开；这里只需记住：**对话先经 chat_template 变成带 `<|im_start|>`/`<|im_end|>` 标记的纯文本，再交给 tokenizer 编码成 id。**

## 练习

1. MiniMind 为什么用 6400 这么小的词表？对小模型它省在哪里，代价是什么？
2. `<|im_start|>` 和 `<|im_end|>` 的 id 分别是多少，各自扮演 tokenizer 配置里的什么角色？
3. MiniMind 为什么不会遇到「这个字不在词表里」的 unk 问题？这里起作用的是 BPE 算法本身，还是它的 Byte-Level 配置？
4. WordPiece 合并相邻子词时看的是频率，还是别的量？它和 BPE 在这种量上的差别意味着两者会偏爱哪类合并？
5. Unigram 和 BPE 在「构造词表」这件事上的方向有什么不同？这个方向差异带来什么实际影响？

<details>
<summary>参考答案</summary>

1. 小词表让 embedding 层和 lm_head（各 `vocab_size × hidden_size`）的参数大幅缩小，对 0.1B 量级模型省下可观参数预算；代价是编解码效率较低（中文切得更碎），且跨 tokenizer 比 PPL 不公平，需改用 BPB。
2. `<|im_start|>` id=1，是 `bos_token`（消息开始）；`<|im_end|>` id=2，是 `eos_token`（消息结束）。
3. 起作用的是 Byte-Level 配置，不是 BPE 算法本身。MiniMind 用 `ByteLevel` 把文本先拆成字节符号，并让 `initial_alphabet` 覆盖全部 256 个字节；BPE 只负责在这些符号上反复合并。最坏情况会退化到单字节，而任何 UTF-8 文本都能写成字节序列，所以正常输入不会出现无法编码的 token。普通字符级 BPE 若词表外出现未见字符，仍可能有 `unk`。
4. 看的是合并后对整句似然的提升，近似为 `count(ab) / (count(a) × count(b))`，即点互信息，而不是单纯的共现频率。频率会偏爱「A 后面本来就常跟 B」的常见搭配，PMI 偏爱「一起出现得远超偶然」的组合——后者更容易得到有语义黏性的子词。
5. BPE / WordPiece 从小到大做加法（从单字符起步、逐步合并），Unigram 从大到小做减法（先假设大词表、再按 EM 估出的概率删到目标大小）。方向差异的后果之一是 Unigram 是概率模型，同一句话可有多条切分路径、各有概率，编码取最大概率那条；BPE 的 merge 顺序固定，切法唯一。
</details>
