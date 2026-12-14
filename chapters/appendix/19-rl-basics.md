# 延伸：RL 基础——语言生成为什么能写成 MDP

第 7 章从「PPO 的 ratio/clip」直接切进去，读起来顺，但有一步是跳过去的：一条回答的生成过程，凭什么能套上强化学习那套状态、动作、回报？这一篇把跳过去的那段补上——MDP 的五元组怎么落到 token 序列上，值函数与贝尔曼方程在算什么，策略梯度又是怎么从「最大化期望回报」推到 `-log_prob × advantage` 这个骨架的。

它是延伸篇：MiniMind 源码里没有贝尔曼方程，也没有 TD 误差，这些是第 7 章三个脚本共同的数学前提。读完 [01-rl-overview](../07-ppo-grpo/01-rl-overview.md) 再看这篇最合适。

一句话主线：**RL 在 LLM 上不是硬套公式，而是「一条回答就是一条轨迹」这件事恰好让 MDP 的每一格都对得上；对上之后，剩下的问题只有一个——整条轨迹只有一个分数时，怎么把它分摊到每个 token 上。**

## 语言生成就是一个 MDP

MDP 是五元组 $(S, A, P, R, \gamma)$：状态、动作、转移、奖励、折扣。放到语言模型上逐个对应：

| MDP | 语言生成 | 代码里的变量 |
|---|---|---|
| 状态 $s_t$ | prompt + 已生成的 $t$ 个 token | `prompt` + 前缀 |
| 动作 $a_t$ | 从词表里选下一个 token | `completion_ids[:, t]` |
| 动作空间 $\mathcal{A}$ | 整个词表（6400 或 15 万） | `vocab_size` |
| 策略 $\pi_\theta(a_t \mid s_t)$ | 模型输出的 softmax 分布 | `logits[:, -1]` |
| 转移 $P(s_{t+1} \mid s_t, a_t)$ | 把 token 接到前缀后面，**确定性** | 字符串拼接 |
| 奖励 $R$ | 整条回答的分（RM 打分 / 规则校验） | `rewards` |
| 折扣 $\gamma$ | 通常取 1 | — |

两处和经典 RL 不一样，值得单独说。

**转移是确定性的。** 机器人推一下可能滑一下，语言模型把 token 接上去就是接上去，没有随机性。随机性全在策略里——采样下一个 token 时掷的那次骰子。这让「状态」和「历史」可以完全等价，`s_t` 就是那段前缀本身，不需要额外的隐状态。

**奖励在轨迹末尾。** 经典 RL 里每一步都可能拿到奖励（走一步扣一点、到终点给一大笔），语言生成通常在整条回答结束后才打分。这是**延迟奖励**，也是信用分配问题的来源：整条得了 2.1 分，第 37 个 token 该分到多少？

## 回报、值函数、贝尔曼方程

有了奖励，先定义**回报**（return）——从第 $t$ 步往后能拿到的总奖励：

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots$$

$\gamma = 1$ 时它就是从第 $t$ 步到结束的奖励之和。对语言模型，奖励只在末尾一次性给出，所以 $G_t$ 对任何 $t$ 都等于那个末尾分数——除非把「格式奖励」「长度惩罚」这类中间信号也摊到各步上（MiniMind 的 `calculate_rewards` 就把 format reward 和 RM 分数加在一起）。

接着定义两个**值函数**。它俩是 RL 里最容易混的一对：

- **状态值** $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$：处在状态 $s$，按策略 $\pi$ 往下走，平均能拿多少。
- **动作值** $Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$：在状态 $s$ **先做动作 $a$**，之后按 $\pi$ 走，平均能拿多少。

两者差一步动作。这个差就是**优势**，第 7 章反复用的那个量：

$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$$

「做这个动作比按平均水平做，好多少」。PPO 的 critic、GRPO 的组内均值、SPO 的 tracker，本质上都在估这个 $V$。

**贝尔曼方程**把值函数写成递归形式，这是所有 TD 方法的起点：

$$V^\pi(s) = \mathbb{E}_\pi\left[r + \gamma V^\pi(s')\right]$$

一句话：当前状态的值 = 这一步的奖励 + 折扣后的下一个状态的值。它把「一直算到结束」变成「只往前看一步」，好处是不必等轨迹跑完就能估。

对语言模型这条式子还给出一个有用的直觉：**`V(s)` 就是「这句话说到一半，按现在的水平往下写，最后能得几分」**。Coding、数学这类可验证任务里，这个值在正确思路上会平稳偏高，一旦某个 token 走偏（比如把符号写反），$V$ 会骤降——这种「下降」正是该 token 的负优势信号来源。

## 从期望回报到策略梯度

RL 的目标是最大化期望回报：

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$$

轨迹 $\tau$ 由策略采样而来，采样本身不可导，所以不能直接对 $J$ 求梯度。**策略梯度定理**给出了绕开采样的写法：

$$\nabla_\theta J = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot \Psi_t\right]$$

$\Psi_t$ 可以是 $G_t$、$Q^\pi$、或 $A^\pi$，方差依次变小。裸用 $G_t$ 就是 REINFORCE：跑完一条轨迹、拿总回报，把每个 token 的 `log_prob` 朝这个方向推。写成 loss 就是第 7 章那个骨架：

```text
loss = -log_prob(response) * return
```

**为什么要减 baseline。** 若某任务里所有回答都能得 8 分左右，直接用 $G_t = 8$ 会把每条回答的 log-prob 都往上推——梯度方向部分抵消，剩下的是噪声。减去一个与动作无关的 $b(s)$：

$$\nabla_\theta J = \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a \mid s)\,(G_t - b(s))\right]$$

期望不变（因为 $\mathbb{E}[\nabla_\theta \log \pi] = 0$），方差大幅下降。$b(s)$ 的最优取法正是 $V^\pi(s)$，于是「减 baseline」和「用优势」是同一件事的两种说法——这也解释了为什么 PPO 要训 critic：**critic 就是那个 baseline 估计器**。

## TD、自举，与 GAE

$G_t$ 要等到轨迹结束才能算，延迟高；贝尔曼方程允许换成另一种估计：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

叫 **TD 误差**。它用「一步真实奖励 + critic 对下一步的猜测」替掉整段未来。$V$ 本身是估出来的，所以这叫**自举**（bootstrapping）——用估计去估估计。好处是低方差、可在轨迹中途更新；代价是 $V$ 不准时偏差会被放大。

$G_t$（等到底，无偏但方差大）和 $\delta_t$（只看一步，低方差但有偏）是两个极端。**GAE** 在两者之间插一个衰减参数 $\lambda$：

$$A_t^{GAE} = \sum_{l=0}^{\infty}(\gamma\lambda)^l \delta_{t+l}$$

$\lambda = 0$ 退化成单步 TD 误差，$\lambda = 1$ 退化成蒙特卡洛的 $G_t - V(s_t)$。$\lambda$ 调的就是「等多久才下判断」。

放到语言模型上，token 级的 GAE 需要**每个位置都有一个 $V$**，也就是 critic 不能只输出一个标量，要输出 `[B, T]`。MiniMind-3 的 PPO 就是这么做的：`CriticModel` 输出逐 token value，再算 token-level GAE。而 v2 的 `advantage = reward − critic_value` 是 $\lambda = 1$、且 $V$ 只取最后一个有效位置的特例（`values_seq[... , last_indices]`）。

## 落回 MiniMind

把上面几块和第 7 章的三份源码对上：

| 概念 | v2 实现 | 对应位置 |
|---|---|---|
| 轨迹采样 | `model.generate` 生成 completion | `train_ppo.py` / `train_grpo.py` |
| 奖励 | RM 打分 + format reward | `calculate_rewards` |
| baseline | critic 的 value（PPO）、组内均值（GRPO）、tracker（SPO） | 三种脚本各一份 |
| 优势 | `reward − value`，无 GAE | `train_ppo.py` 的 `advantages` |
| 策略梯度 | `-log_prob × advantage` | 三个脚本的 `policy_loss` |

**v2 的 PPO 停在「蒙特卡洛 + critic baseline」这一档**：critic 吃整条 `gen_out`，只取最后一个位置的值当 $V$，`value_loss = mse(value, reward)` 让它直接回归本条得分。这是 $\lambda=1$ 的极端，没有 TD、没有逐 token 的 $V$。好处是简单，坏处是 [02-ppo](../07-ppo-grpo/02-ppo.md) 提过的那个塌缩风险：critic 逼近完美时 $V \to R$、advantage 趋零，学习信号消失。v3 换成 token-level GAE，正是为了避免这一点——逐 token 的 $V$ 不必精确到「预测最终得分」，只需要相对准，优势就从相邻位置的差里长出来。

GRPO 把 baseline 完全绕开 critic，用同 prompt 的组内均值当 $V$ 的估计：

$$A_i = \frac{R_i - \mathrm{mean}(R_{\text{group}})}{\mathrm{std}(R_{\text{group}})}$$

这在数学上就是「用蒙特卡洛采样估的 baseline」。它不需要训练额外网络，代价是每组都要多采几条回答（[03-grpo](../07-ppo-grpo/03-grpo.md) 的 `num_generations=8`），而且组内全对或全错时标准差为 0，优势失效——[附录 05](05-grpo-variants.md) 讲 DAPO 时提到的「动态采样丢弃退化组」，针对的就是这个。

SPO 的 `AutoAdaptiveValueTracker` 是第三种 baseline：不训网络、也不按组算，而是维护一个随训练自适应移动的标量。三条路线（训 critic / 组内均值 / 自适应 tracker）放在一起看，差别只在**怎么估 $V$**，策略梯度那一层完全一样。

## 常见误区

- **「RL 在 LLM 上只是换个 loss」**——不。换掉的是训练数据从哪来：SFT / DPO 的数据是现成的，RL 的数据是当前策略现场采样出来的。这个闭环才决定了后面那一堆稳定化技巧的必要性。
- **「advantage 就是 reward」**——不。advantage 是 reward 减去 baseline，衡量「比预期好多少」。直接用 reward 会让模型把「题目容易」当成「答得好」。
- **「PPO 的 critic 是可选的」**——在 v2 的实现里它确实被简化到了极点，但「减 baseline」这一步不能省。GRPO 省掉 critic 网络，不等于省掉 baseline，它只是把 baseline 换成组内均值。
- **「$\gamma$ 在 LLM 里很重要」**——通常直接取 1。回答长度有限，不做长期折扣；真正影响信用分配的是 $\lambda$ 和 baseline 的构造方式。
- **「延迟奖励是 LLM 特有的问题」**——不是，经典 RL 里下棋也是终局才给胜负。LLM 的特殊之处是轨迹特别长（几百到几千个动作）而奖励点极少（通常一个）。

## 练习

1. 状态、动作、策略在语言生成里分别对应什么？转移为什么是确定性的？
2. $V(s)$ 和 $Q(s,a)$ 的差别是什么？为什么说二者之差就是优势？
3. 策略梯度里减 baseline 为什么不改变梯度的期望？最优的 baseline 是什么？
4. TD 误差和蒙特卡洛回报各自的偏差与方差特征是什么？GAE 的 $\lambda$ 在调什么？
5. v2 PPO 的 `advantage = reward − critic_value` 相当于 GAE 的哪个极端？
6. GRPO 没有 critic，它用什么替代 $V$？这个替代在什么情况下失效？

<details>
<summary>参考答案</summary>

1. 状态是 prompt + 已生成前缀，动作是下一个 token，策略是模型对词表输出的 softmax 分布。转移是把 token 接到前缀后面，属于确定性拼接，随机性只来自策略采样。
2. $V(s)$ 是在状态 $s$ 按策略走下去的平均回报，$Q(s,a)$ 是先固定做动作 $a$ 之后的平均回报。两者只差一步动作，$Q - V$ 就是「这个动作比平均水平好多少」，即优势。
3. 因为 $\mathbb{E}_{a \sim \pi}[\nabla_\theta \log \pi_\theta(a|s)] = 0$，减去任何只依赖状态的 $b(s)$ 都不改变期望；它只削掉与动作无关的那部分方差。最优 baseline 是 $V^\pi(s)$。
4. 蒙特卡洛 $G_t$ 等到轨迹结束，无偏但方差大；单步 TD 误差只用一步奖励加自举，方差小但 $V$ 不准时有偏。GAE 的 $\lambda$ 控制两者混合比例：$\lambda=0$ 全是单步 TD，$\lambda=1$ 退回蒙特卡洛。
5. 相当于 $\lambda = 1$（蒙特卡洛）且 $V$ 只在整条序列上取一个值。它没有 TD 自举，也没有逐 token 的价值估计。
6. 用同一个 prompt 采样出的多条回答的组内均值（再除以标准差归一）。当一组回答全对或全错时标准差趋近 0，优势失去意义，这就是 DAPO 动态采样要丢弃的退化组。
</details>
