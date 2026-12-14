# 推理入口：eval_llm、WebUI、OpenAI API

训练出权重后怎么用它？MiniMind 给了三个入口：命令行 `eval_llm.py`、Streamlit 网页 `scripts/web_demo.py`、OpenAI 兼容服务 `scripts/serve_openai_api.py`。它们看着是三个脚本，核心链路其实一模一样——区别只是外面包了 CLI、网页还是 HTTP。

共享主线：

```text
messages → apply_chat_template(add_generation_prompt=True) → tokenizer → model.generate(...) → streamer / decode → 用户看到回答
```

![推理与服务层链路](../../images/inference-service-flow.svg)

## 三个入口

| 入口 | 文件 | 用途 | 输出 |
|---|---|---|---|
| CLI | `eval_llm.py` | 实验、固定 prompt、手动测试、看速度 | 终端打印 |
| WebUI | `scripts/web_demo.py` | 浏览器聊天体验、多轮对话 | 页面流式刷新 |
| API | `scripts/serve_openai_api.py` | OpenAI 兼容 HTTP 服务 | JSON / SSE 流式 |

做实验优先用 `eval_llm.py`：最短、离模型加载和 `generate` 最近、不需要先懂 Web/HTTP。

## 共享核心：add_generation_prompt 是关键

对齐后的聊天模型，推理时不是把用户原句直接塞进去，而是先组织成消息列表、过 chat template（`eval_llm.py` 的 `main`）：

```python
templates = {"conversation": conversation, "tokenize": False, "add_generation_prompt": True}
inputs = tokenizer.apply_chat_template(**templates) if args.weight != 'pretrain' else (tokenizer.bos_token + prompt)
```

`add_generation_prompt=True` 在末尾补上 `<|im_start|>assistant\n`，等于告诉模型「用户问完了，该你 assistant 回答了」。没有这个起始提示，模型可能继续补用户文本而不是开始回答。这和 SFT 的 assistant-only 监督是一对的（[05-sft](../05-sft/01-assistant-only-supervision.md)）：训练时模型学的就是「看到 assistant 起始后续写回复」，推理时要给同样的格式暗示。

注意 `pretrain` 权重例外：它不是聊天模型，直接用 `bos_token + prompt` 续写，不套 chat template。

生成统一走 `model.generate`（`do_sample` / `top_p` / `temperature`），配 `TextStreamer` 边生成边打印。`generate` 底层仍是 [KV cache](01-kv-cache-and-generate.md) 那套自回归增量生成——这些服务脚本只是包装，没有新增推理机制。

## 三个入口怎么各自包装

- **eval_llm.py（CLI）**：`init_model` 按 `--load_from` 选原生 `.pth` 或 transformers 目录（[03-weight-formats](03-weight-formats.md)），内置 8 条 prompt 自动测试或手动输入，`TextStreamer` 流式打印，可显示 `tokens/s`。
- **web_demo.py（Streamlit，329 行）**：用 `st.session_state.messages` 存多轮对话、`st.chat_input` 收输入，流式靠 `TextIteratorStreamer` + `Thread(target=model.generate)`（生成在子线程、主线程取流刷新页面），另有重生成/删除按钮。模型核心仍是 `model.generate`。
- **serve_openai_api.py（FastAPI，178 行）**：暴露 `POST /v1/chat/completions`，请求体用 pydantic `ChatRequest`，流式用自定义 `CustomStreamer`（把生成文本推进 `Queue`）+ `Thread` 产出 SSE。接口模仿 OpenAI，所以 FastGPT、OpenWebUI、Dify 等能像调 OpenAI 一样调它。

三者的差异全在「怎么收输入、怎么吐输出」，模型推理那一步没有任何新机制。

## 服务里真正决定吞吐的两个量

上面三个入口都只管单条请求。一旦要同时服务几十个会话，瓶颈就从「模型算得慢不慢」变成「GPU 有多少时间在等」。衡量这件事的指标是两个时间：

| 指标 | 全称 | 量的什么 |
|---|---|---|
| TTFT | Time To First Token | 从请求进来到吐出第一个 token 的延迟 |
| TPOT | Time Per Output Token | 第一个 token 之后，每多一个 token 的平均耗时 |

用户感知的是 TTFT——等多久才开始有字。总时间则是 `TTFT + TPOT × 输出长度`。这两个量的成因完全不同：

- **TTFT 主要由 prefill 决定**：整个 prompt 一次性过一遍所有层，`[T, T]` 的 attention 矩阵在这时候算完。prompt 越长 TTFT 越高，且随长度超线性增长。
- **TPOT 主要由 decode 决定**：每步只处理一个 token，但要把整个模型的权重从显存读一遍。这是**带宽受限**，不是算力受限——GPU 的计算单元大部分时间在等数据。

这个区分很重要，因为它决定了优化手段该往哪边使劲。TTFT 高查 prompt 长度、查有没有命中前缀缓存；TPOT 高查 batch 大小、查量化、查是不是该上投机解码。

**批处理是提高吞吐的核心，但它同时抬高两个延迟。** 把 N 条请求拼成一个 batch，一次前向吃下 N 条，GPU 利用率上去了，吞吐也上去了；代价是每条请求都要等别人一起走完这一步，TTFT 和 TPOT 都会变差。所以「吞吐」和「延迟」在服务里是两条不同的曲线，SLA 通常写的是延迟，而成本看的是吞吐。

早期框架用的是**静态批处理**：攒够一批就一起跑到全部结束，短请求要等长请求。这浪费得很明显——批里 10 条请求，1 条生成 500 token、9 条各 50 token，那 9 条有 450 步是空转。

**连续批处理**（continuous batching，也叫 in-flight batching）改的是这一点：不按「批」为单位调度，而按「步」为单位。每一步结束时，把已经生成完的请求移出 batch，把排队的新请求加进来。这样 batch 的大小是动态的，短请求完成就腾出位置，GPU 不再空转。

它和 [PagedAttention](../appendix/18-memory-and-serving.md) 是一对：连续批处理要频繁增删 batch 成员，而每个成员都带着自己的 KV cache，只有把 KV cache 做成可分页分配的形状，增删才不会因为显存碎片卡住。

MiniMind 的三个入口都是单请求串行，没有 batch 调度、没有 KV cache 复用。对它来说这是对的——26M 的模型、教学用途、单用户体验。但把同一份 `generate` 放到真实服务里，这两个时间指标和批处理策略就是第一件要补的事。

## 练习

1. 三个推理入口共享的核心链路是什么？它们的区别在哪？
2. `add_generation_prompt=True` 起什么作用？为什么 `pretrain` 权重不套 chat template？
3. `web_demo.py` 和 `serve_openai_api.py` 用什么方式实现「边生成边输出」？
4. TTFT 和 TPOT 分别由哪一阶段决定？为什么 prompt 变长时 TTFT 增长比 TPOT 快？
5. 连续批处理相比静态批处理解决了什么问题？它为什么需要 PagedAttention 配合？
6. 为什么说 decode 阶段是带宽受限而不是算力受限？

<details>
<summary>参考答案</summary>

1. 共享 `messages → apply_chat_template → tokenizer → model.generate → streamer/decode`；区别只在外层包装是 CLI、Streamlit 网页还是 FastAPI HTTP 服务。
2. 它在末尾补 `<|im_start|>assistant\n`，提示模型开始生成 assistant 回复，与 SFT 的 assistant-only 监督对应；`pretrain` 不是聊天模型，直接 `bos+prompt` 续写。
3. 都用子线程跑 `model.generate` + streamer：web_demo 用 `TextIteratorStreamer`，serve_openai_api 用 `CustomStreamer` 把文本推进 `Queue` 再吐 SSE。
4. TTFT 由 prefill 决定，整段 prompt 一次过所有层；TPOT 由 decode 决定，每步只处理一个 token 但要把权重读一遍。prompt 变长会让 attention 的 `[T, T]` 计算量按平方涨，而 TPOT 与 prompt 长度基本无关，所以 TTFT 涨得更快。
5. 静态批处理要等整批都生成完才能换人，短请求陪长请求空转。连续批处理按步调度，生成完的请求立刻移出、新请求立刻加入，GPU 不再空等。它需要 KV cache 能按请求动态分配和回收，这正是 PagedAttention 提供的能力——否则频繁增删会撞上显存碎片。
6. 因为每步只算一个 token，矩阵乘里 `m=1`，GPU 的算力单元大量闲置，而必须把整个模型的权重从 HBM 读进 SM。耗时由「读多少字节」而不是「算多少次乘加」决定，所以说带宽受限。
</details>
