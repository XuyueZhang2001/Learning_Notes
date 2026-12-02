# 大模型后训练方法

后训练从预训练模型出发，用示范回答、人类偏好或可验证奖励调整模型行为。读这些方法时，可以先问三个问题：**训练信号从哪里来，训练数据什么时候生成，模型怎么更新。** SFT、RFT 和 DPO 各自定义了如何从给定数据学习。RLHF 和 RLVR 描述强化学习的奖励来源。PPO 和 GRPO 提供策略更新规则，因此可以组合成 **RLHF + PPO** 或 **RLVR + GRPO**。

## 1. 基础符号与自回归生成

| 符号 | 含义 |
| --- | --- |
| $`x`$ | 题目或提示词（prompt） |
| $`y=(y_1,\ldots,y_T)`$ | 一条完整回答，包含 $`T`$ 个 token |
| $`y_{<t},\ s_t=(x,y_{<t})`$ | 生成第 $`t`$ 个 token 前的回答前缀和完整上下文 |
| $`\pi_\theta(y_t\mid s_t)`$ | 当前策略在该上下文下给指定 token 的条件概率 |
| $`\pi_\theta(y\mid x)`$ | 当前策略生成整条指定回答的概率 |

按概率链式法则，整段回答的概率是各步条件概率的乘积。取对数以后，乘积变成求和。

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid s_t),
\qquad
\log \pi_\theta(y\mid x)=\sum_{t=1}^{T}\log \pi_\theta(y_t\mid s_t).
```

**Teacher forcing** 用数据里已有的前缀和下一个 token。假设候选回答里写着「结果是 42」，模型读入「题目 + 结果是」，计算给指定后续 token 的概率。实现时，可把整段序列送进有因果掩码的模型，一次前向计算各位置的概率。

**自回归采样**则从模型的下一个 token 分布里抽取一个 token，把抽到的结果接到前缀，再接着生成。模型生成的整条回答是一条 rollout。这个区别决定了我们能否用一份固定的回答数据反复训练。

## 2. SFT、冷启动与拒绝采样微调

### 2.1 SFT（Supervised Fine-Tuning，监督微调）

SFT 从「题目 $`x`$ + 示范回答 $`y^\star`$」学习。每个监督位置用示范里的前缀预测下一 token。最大化示范的条件概率，等价于最小化负对数似然，也就是标准的 token 级交叉熵。

```math
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,y^\star)\sim\mathcal D}
\left[\sum_{t=1}^{|y^\star|}
\log \pi_\theta(y_t^\star\mid x,y_{<t}^\star)\right].
```

如果示范包含完整推导，各步推导都能提供监督。如果示范只包含最终答案，直接监督就集中在答案的 token 上。上式写的是对回答 token 求和，实际训练也常对有效监督 token 取平均。

### 2.2 冷启动 SFT

**冷启动描述这一步在流程中的作用，SFT 描述这一步的训练方法。** 在正式做推理 RL 前，用少量高质量示范微调预训练模型，可以让模型更容易生成可读、可判分的回答，也可能提高采到正确解法的概率。

> 以二元对错奖励的 GRPO 为例。如果某道题的一组回答全部答错，组内没有奖励差异。冷启动若能让模型偶尔答对，同一道题就可能同时产生高分和低分回答，为组内优势提供信号。

### 2.3 RFT（Rejection Sampling Fine-Tuning，拒绝采样微调）

对同一道题用生成模型 $`\pi_{\mathrm{gen}}`$ 采样多份回答，根据规则筛选，再把保留下来的解答当作 SFT 示范。设 $`a^\star(x)`$ 为题目的标准答案，一个简单的筛选规则是：

```math
y_i\sim \pi_{\mathrm{gen}}(\cdot\mid x),\qquad
\mathcal D_{\mathrm{keep}}
=\bigl\{(x,y_i):\operatorname{ans}(y_i)=a^\star(x)\bigr\}.
```

```math
\mathcal L_{\mathrm{RFT}}(\theta)
=-\mathbb E_{(x,y)\sim\mathcal D_{\mathrm{keep}}}
\left[\log\pi_\theta(y\mid x)\right].
```

**判分决定哪些回答进入训练集，SFT 损失负责更新参数。** 例如，验题规则只检查最终答案时，一条碰巧答对但推导出错的回答也可能通过。离线 RFT 先构建并固定数据。在迭代式 RFT 中，可以用更新后的模型采集下一批数据，对每批保留样本的更新仍用 SFT。

## 3. RLHF 与 RLVR：强化学习的奖励来源

### 3.1 RLHF（Reinforcement Learning from Human Feedback）

以 InstructGPT 的主要流程为例，先收集人类示范做 SFT，再让标注者比较同一道题的候选回答。用偏好对训练奖励模型 $`r_\phi`$，使它对优选回答 $`y^+`$ 给出比劣选回答 $`y^-`$ 更高的分数。一对回答的 Bradley–Terry 损失可写成：

```math
\ell_{\mathrm{RM}}(\phi)
=-\log\sigma\!\bigl(r_\phi(x,y^+)-r_\phi(x,y^-)\bigr),
\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
```

进入策略训练阶段后，奖励模型为新生成的回答打分，参考模型 $`\pi_{\mathrm{ref}}`$ 提供基准概率。以常用的 KL 正则化目标表示：

```math
\begin{aligned}
J_{\mathrm{RLHF}}(\theta)
&=\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}
\left[r_\phi(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right]\\
&=\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]
-\beta\,\mathbb E_x\!\left[
D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right].
\end{aligned}
```

- $`r_\phi(x,y)`$ 是**一份回答的奖励**。$`J_{\mathrm{RLHF}}(\theta)`$ 是**当前策略的整体目标值**，要对题目和当前策略生成的回答取期望。若平均奖励为 2.0，加权后的平均 KL 惩罚为 0.3，则该目标值为 1.7。
- InstructGPT 用强化学习前的 SFT 模型作为参考。当前策略从同一个 SFT 模型初始化时，两者的分布相同，KL 为零。
- **奖励模型可以间接影响训练中观察到的 KL。** 固定当前策略和参考策略时，KL 由两者的分布决定。奖励模型的偏好改变了策略更新的方向，更新后的策略可能离参考模型更远。对于上式，把奖励整体乘以 $`c>0`$，等效于在原奖励尺度下把 KL 的权重改成 $`\beta/c`$。

### 3.2 RLVR（Reinforcement Learning with Verifiable Rewards）

RLVR 用可自动验证的规则给奖励。例如，数学题可以检查提取出的答案是否匹配标准答案：

```math
r_{\mathrm{ver}}(x,y)=\mathbf 1\{\operatorname{ans}(y)=a^\star(x)\},\qquad
J_{\mathrm{RLVR}}(\theta)
=\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}[r_{\mathrm{ver}}(x,y)].
```

在这个只有二元正确性奖励的例子里，期望奖励就是平均答对概率。判分可以是离散的，因为策略梯度对回答的**生成概率**求导。由 $`\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta`$ 得到：

```math
\nabla_\theta J_{\mathrm{RLVR}}
=\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}
\left[r_{\mathrm{ver}}(x,y)\,\nabla_\theta\log\pi_\theta(y\mid x)\right].
```

实际训练时，PPO 或 GRPO 可以把验证器给的奖励转成优势，再据此更新策略。若验证器只看最终答案，它提供的是**整段回答的结果信号**。把这份信号分配给各个生成步骤，是后续优势估计要处理的问题。

## 4. PPO：从经典强化学习到大模型

### 4.1 原始 PPO：与环境交互并优化长期回报

PPO 最初是用于一般强化学习任务的策略优化方法。以模拟机器人学走路为例，第 $`t`$ 步先观察状态 $`s_t`$，从旧策略 $`\pi_{\mathrm{old}}(\cdot\mid s_t)`$ 采样动作 $`a_t`$，如关节力矩。环境执行动作，给出即时奖励 $`r_t`$ 和下一状态 $`s_{t+1}`$。

```math
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}\!\left[
\sum_{t=1}^{T}\gamma^{t-1}r_t\right].
```

这里 $`\tau`$ 是一条轨迹，$`T`$ 是最后一次动作的编号，$`\gamma`$ 是折扣因子。$`r_t`$ 只记录执行第 $`t`$ 个动作后收到的奖励，求和才得到整条轨迹的回报。

**策略（actor）**输出状态下的动作分布。**价值模型（critic）**估计从当前状态出发，继续按策略行动可获得的回报。动作优势衡量「先选这个动作」比「按当前策略选择动作」好多少：

```math
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t),\qquad
V^\pi(s_t)=\mathbb E_{a\sim\pi(\cdot\mid s_t)}[Q^\pi(s_t,a)].
```

其中 $`Q^\pi(s_t,a_t)`$ 是先执行指定动作、之后继续按策略行动的预期回报。优势为正时，该动作比该状态下的策略平均水平更好。

### 4.2 GAE：从即时奖励和价值预测估计优势

TD 残差 $`\delta_t`$ 比较「执行动作后得到的即时奖励加下一状态价值」与「执行动作前的价值预测」。广义优势估计（GAE）对后续残差加权求和：

```math
\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),\qquad
\hat A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
```

- $`\gamma`$ 折扣未来奖励，$`\lambda`$ 控制向后合并多步残差的程度。
- $`\lambda=0`$ 时，优势估计只剩当前一步的 TD 残差，更依赖 critic 的一步预测。
- $`\lambda=1`$ 时，中间状态的价值项可以逐项抵消。完整轨迹结束后没有未来奖励，所以真实终态的价值取零。

> *三步轨迹推导。* 令 $`V_k=V_\psi(s_k)`$。在 $`\lambda=1`$ 时，中间的 $`\gamma V_2`$ 和 $`\gamma^2V_3`$ 都各出现一正一负。

```math
\begin{aligned}
\hat A_1
&=\delta_1+\gamma\delta_2+\gamma^2\delta_3\\
&=(r_1+\gamma V_2-V_1)
+(\gamma r_2+\gamma^2V_3-\gamma V_2)
+(\gamma^2r_3+\gamma^3V_4-\gamma^2V_3)\\
&=r_1+\gamma r_2+\gamma^2r_3-V_1+\gamma^3V_4.
\end{aligned}
```

例如，取 $`\gamma=0.9`$、$`(r_1,r_2,r_3)=(0,0,1)`$、$`(V_1,V_2,V_3,V_4)=(0.4,0.5,0.3,0)`$。此时折扣回报是 $`0.9^2=0.81`$，所以 $`\hat A_1=0.81-0.4=0.41`$。结束奖励已计入 $`r_3`$，$`V_4`$ 只描述结束之后的未来回报。如果只是采样到时间上限而提前截断，公式还可以保留末端价值预测来补上未来回报。

### 4.3 PPO-Clip：用旧轨迹更新策略

旧策略采集的数据里已经有动作 $`a_t`$。用当前策略和旧策略给该动作的概率比 $`\rho_t`$，可以在固定的采样状态下重新加权旧动作样本。连续控制中，策略输出连续动作的概率密度，下面的比值用的是密度比。

```math
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},\qquad
C(\rho,A)=\min\bigl(\rho A,\,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A\bigr).
```

```math
L^{\mathrm{CLIP}}(\theta)=\mathbb E_t[C(\rho_t,\hat A_t)].
```

最大化这批样本的平均目标时，正优势推动已采样动作的概率上升，负优势推动其下降。比较未裁剪项和裁剪项，再取较小值，使单条样本在更新已经足够大时停止提供额外推动。以下取 $`\epsilon=0.2`$：

| 情形 | 代入目标 | 对这条样本的影响 |
| --- | --- | --- |
| 正优势，概率比为 1.4 | $`C=\min(1.4\hat A_t,1.2\hat A_t)=1.2\hat A_t`$ | 继续增大概率比，目标保持不变 |
| 正优势，概率比为 0.6 | $`C=\min(0.6\hat A_t,0.8\hat A_t)=0.6\hat A_t`$ | 提高概率比仍能提高目标 |
| 负优势，概率比为 0.6 | $`C=\min(0.6\hat A_t,0.8\hat A_t)=0.8\hat A_t`$ | 继续减小概率比，目标保持不变 |

> *概率例子。* 旧策略给某个离散动作的概率是 10%，当前策略是 14%，所以 $`\rho=1.4`$。在正优势下，从 14% 提高到 16% 都对应同一个 $`1.2\hat A_t`$。该项的梯度为零，其他样本的梯度仍可通过共享参数改变这个概率。12% 是**该样本进入平坦区的位置**。

同一轮更新时，旧策略的概率和这批样本的优势估计保持固定。当前策略可以用同一批轨迹做多次小批量更新，之后再用更新后的策略重新采样。PPO 原论文也给出了自适应 KL 惩罚版，它通过旧策略和当前策略之间的 KL 调整惩罚系数，以控制每轮更新。

### 4.4 迁移到语言模型

| 经典控制中的量 | 大模型 PPO 中的对应 |
| --- | --- |
| 状态 $`s_t`$ | 题目加已生成的回答前缀 |
| 动作 $`a_t`$ | 生成下一个 token |
| 轨迹 $`\tau`$ | 从开始到结束生成一份回答 |
| 环境奖励 $`r_t`$ | 可以由奖励模型或验证器提供，任务分数可集中在回答结尾 |
| 旧策略 $`\pi_{\mathrm{old}}`$ | 负责生成这一批回答的模型快照 |

还可以在 RLHF 目标中使用一个对 SFT 参考模型的 KL 惩罚。**原始 PPO 的自适应 KL 版本比较本轮旧策略与当前策略，经典 RLHF 的参考 KL 度量当前策略偏离 SFT 基准的程度。** 两个比较对应不同的时间尺度。

## 5. GRPO：用同题回答的组内表现估计优势

### 5.1 从组内奖励到优势

对同一个题目采样 $`G`$ 份回答，由奖励模型或验证器给出 $`r_1,\ldots,r_G`$。在只监督最终结果的 GRPO 中，以同题回答的平均奖励作为基线。以下用总体标准差说明计算：

```math
\bar r=\frac{1}{G}\sum_{i=1}^{G}r_i,\qquad
s_r=\sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_i-\bar r)^2},\qquad
\hat A_{i,t}=\hat A_i=\frac{r_i-\bar r}{s_r}\quad(s_r>0).
```

组内基线让 GRPO 可以省去单独的 critic。举例来说，4 份回答的奖励为 $`(1,0,0,0)`$ 时，均值为 $`1/4`$，总体标准差为 $`\sqrt{3}/4`$。最高分回答的优势为 $`\sqrt{3}`$，其余三份的优势为 $`-1/\sqrt{3}`$。组内分数全相同时，$`s_r=0`$，实践中可以把这组优势置零或跳过该组，奖励差异产生的策略更新信号为零。若仍保留该组参与独立的 KL 项，该项仍可能产生梯度。

### 5.2 从 token 目标项到整体训练目标

令 $`y_{i,t}`$ 为第 $`i`$ 份回答的第 $`t`$ 个 token，$`s_{i,t}`$ 为生成这个 token 前的上下文。原始 GRPO 在同一个 token 上计算两种概率比：

```math
\rho_{i,t}
=\frac{\pi_\theta(y_{i,t}\mid s_{i,t})}{\pi_{\mathrm{old}}(y_{i,t}\mid s_{i,t})},\qquad
u_{i,t}
=\frac{\pi_{\mathrm{ref}}(y_{i,t}\mid s_{i,t})}{\pi_\theta(y_{i,t}\mid s_{i,t})}.
```

在固定上下文下，$`u-\log u-1`$ 是 $`k_3`$ 形式的 KL 估计项。它逐样本非负。当 token 来自当前策略时，$`\mathbb E_{\pi_\theta}[u]=1`$，所以它的期望等于 $`D_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\mathrm{ref}})`$。原始 GRPO 的目标在旧策略收集的 rollout 上计算该项。

```math
J_{\mathrm{GRPO}}(\theta)=
\mathbb E_{x,\,\{y_i\}_{i=1}^G\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[
\frac1G\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}
\left(C(\rho_{i,t},\hat A_{i,t})-\beta\bigl(u_{i,t}-\log u_{i,t}-1\bigr)\right)
\right].
```

**“每个 token 的目标项”是括号里的一个标量。** 例如，假设「答案 是 42」正好分成三个 token。计算末尾 token 对目标的贡献时，三个模型都读取「题目 + 答案 是」，然后给指定 token 42 算概率。三个 token 共享整段回答的优势，但各自的概率比和 KL 估计项可以不同。原始 GRPO 先对一份回答的 token 取平均，再对同题的多份回答取平均，最后跨题目求平均来更新同一套模型参数。

## 6. DPO：从 RLHF 目标推导偏好损失

DPO（Direct Preference Optimization）用同题的优选、劣选回答训练语言模型。推导中的 $`r(x,y)`$ 表示**一份完整回答的潜在偏好奖励**。在人类偏好数据里，通常可以直接观察到哪一份被选中。Bradley–Terry 模型把两份回答的奖励差映射成偏好概率：

```math
P(y^+\succ y^-\mid x)=\sigma\!\bigl(r(x,y^+)-r(x,y^-)\bigr).
```

### 6.1 为什么两份回答用同一个最优策略？

固定题目 $`x`$、奖励函数 $`r`$ 和参考策略 $`\pi_{\mathrm{ref}}`$，最大化期望奖励减去 KL 惩罚。这个分布优化问题的最优策略是：

```math
\pi^\star(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)},\qquad
Z(x)=\sum_{y'}\pi_{\mathrm{ref}}(y'\mid x)\exp(r(x,y')/\beta).
```

$`Z(x)`$ 对所有可能回答的未归一化权重求和，让概率之和为 1。将上式代回正则化目标，可把关于策略的部分写成 $`\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\,\|\,\pi^\star)`$，所以最优时 $`\pi=\pi^\star`$。

**$`\pi^\star(\cdot\mid x)`$ 是同一道题上覆盖所有可能回答的一个分布。** 代入 $`y^+`$ 或 $`y^-`$，分别读出同一分布中两条回答的概率。重排上式：

```math
r(x,y)=\beta\log\frac{\pi^\star(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
```

### 6.2 为什么取奖励差后，参考模型仍保留？

两条回答对应同一个 $`x`$，所以取差时 $`\beta\log Z(x)`$ 抵消。参考模型对两条回答给出的概率通常不同，其相对概率保留在括号中：

```math
r(x,y^+)-r(x,y^-)
=\beta\left[
\log\frac{\pi^\star(y^+\mid x)}{\pi^\star(y^-\mid x)}
-\log\frac{\pi_{\mathrm{ref}}(y^+\mid x)}{\pi_{\mathrm{ref}}(y^-\mid x)}
\right].
```

把策略用可训练的 $`\pi_\theta`$ 表示，定义 $`d_\theta(x,y)`$ 并代入 Bradley–Terry 的负对数似然：

```math
d_\theta(x,y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},\qquad
\ell_{\mathrm{DPO}}=-\log\sigma\!\left(
\beta[d_\theta(x,y^+)-d_\theta(x,y^-)]
\right).
```

> *相对偏好示例。* 参考模型给优选回答的生成概率是劣选回答的 4 倍。如果当前模型也给 4 倍，括号内的偏好变化是 $`\log 4-\log 4=0`$。如果当前模型给 8 倍，变化是 $`\log 8-\log 4=\log 2`$。DPO 衡量的是当前模型对优选回答的相对偏好比参考模型增强了多少。

标准 DPO 通常用同一个 SFT 检查点初始化待训练策略和固定参考模型。原始流程先准备并标注偏好数据。训练时，用 teacher forcing 分别给已有的优选和劣选回答算序列概率，然后直接计算偏好损失。**生成候选回答属于数据准备环节，参数更新阶段使用固定的偏好对。** DPO 用当前和参考策略的概率比隐式表示奖励，损失直接更新语言模型。

## 7. 方法对照与实际训练流程

### 7.1 数据、采样和更新目标

| 方法 | 训练数据 | 监督或奖励信号 | 候选回答何时生成 | 参数更新 |
| --- | --- | --- | --- | --- |
| SFT | 题目与示范回答 | 示范里的目标 token | 示范可事先准备 | 最小化示范回答的负对数似然 |
| RFT | 题目与筛选后的回答 | 通过筛选的回答作为示范 | 每轮筛选前生成，离线版可一次生成 | 对保留样本做 SFT |
| DPO | 题目、优选回答、劣选回答 | 成对偏好 | 标准版本在训练前准备 | 最小化以参考模型为基准的偏好损失 |
| PPO | 当前一轮策略采集的轨迹 | 环境、奖励模型或验证器给分，常用 critic 估计优势 | 每轮策略更新前收集，可复用若干次 | 最大化裁剪目标并训练价值模型 |
| GRPO | 同一题目下的多份采样回答 | 奖励模型或验证器给分，组内标准化估计优势 | 每轮从采样策略收集同题回答 | 最大化组内优势加权的裁剪目标，可加入参考 KL 项 |

**在策略采样（on-policy sampling）** 用当前轮的策略采数据，更新以后再刷新。PPO、GRPO 里的旧策略就是当轮采样时的快照，采样数据可以在本轮更新时复用。**离线训练**先准备好并固定数据，参数更新在这份数据上进行。标准 SFT 和 DPO 属于这种数据使用方式，即使数据最初也是某个模型生成的。

用公式表示，第 $`k`$ 轮在策略采样的数据来自当轮策略 $`\pi_{\theta_k}`$，随后用这批数据更新。离线训练对固定数据集中的样本 $`z_i`$ 计算平均损失。

```math
\begin{aligned}
\text{On-policy:}\quad &y_i^{(k)}\sim\pi_{\theta_k}(\cdot\mid x_i),\quad
\mathcal D_k=\{(x_i,y_i^{(k)})\}_{i=1}^{N}.\\
\text{Offline:}\quad &
\min_\theta\,\frac1N\sum_{i=1}^{N}\ell_\theta(z_i),
\qquad\mathcal D=\{z_i\}_{i=1}^{N}\ \text{fixed}.
\end{aligned}
```

### 7.2 当前策略、旧策略与参考策略

| 模型 | 什么时候固定或更新 | 负责什么 |
| --- | --- | --- |
| 当前策略 $`\pi_\theta`$ | 优化时更新 | 计算当前的 token 或回答概率 |
| 旧策略 $`\pi_{\mathrm{old}}`$ | 同一批 rollout 的更新期间固定，下一轮采样时通常刷新 | 提供生成这批数据时的概率，用于 PPO 和 GRPO 的概率比 |
| 参考策略 $`\pi_{\mathrm{ref}}`$ | 经典 RLHF 与标准 DPO 常冻结 RL 或 DPO 开始前的模型。迭代版 GRPO 也可按较长周期刷新 | 为 RLHF 和 GRPO 提供 KL 基准，为 DPO 提供相对偏好的基准 |
| 奖励模型 $`r_\phi`$ | 经典 RLHF 先从偏好数据训练，策略优化阶段通常冻结 | 给回答提供标量分数 |
| 价值模型 $`V_\psi`$ | 用策略采样得到的回报相关目标训练 | 预测从某个状态出发的未来回报，辅助 PPO 估计优势 |

### 7.3 典型训练流程

- **InstructGPT**：预训练模型 → 用人类示范做 SFT → 用人类偏好对训练奖励模型 → 以 SFT 模型为参考，用 PPO 优化策略。
- **DeepSeek-R1-Zero**：从预训练基座直接开始 RL，用 GRPO 更新策略，规则奖励包括正确性和格式。
- **DeepSeek-R1**：冷启动 SFT → 第一阶段推理 RL → 用强化后的模型生成并筛选推理样本，搭配非推理数据做 SFT → 第二阶段 RL，兼顾推理能力和偏好对齐。前一次 SFT 给推理 RL 一个起点，后一次 SFT 把筛选出的好解法变成新的监督数据。

## 参考资料

- Schulman 等，2015。GAE、TD 残差和偏差与方差的权衡。[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- Schulman 等，2017。第 3–5 节介绍 PPO-Clip、自适应 KL 惩罚和 actor–critic 训练流程。[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Ouyang 等，2022。第 3 节及图 2 展示 InstructGPT 的示范微调、奖励模型和 PPO。[Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- Rafailov 等，2023。第 4 节的式 (4)–(7) 推导最优策略、奖励差和 DPO 损失。[Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- Shao 等，2024。第 4.1 节介绍 GRPO，附录 A.1 对照 SFT、拒绝采样微调、DPO、PPO 和 GRPO。[DeepSeekMath](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI，2025。第 2–3 节介绍规则奖励、R1-Zero 和 R1 的多阶段训练。[DeepSeek-R1](https://arxiv.org/abs/2501.12948)
