---
title: "SPT 引导的交互蒸馏：从协同信息分解到概率预测学习"
date: "研究设想 · 2026 年 11 月 15 日修订"
lang: zh-CN
---

# 正文

<!-- Insertion — active experiment protocol, 2026-11-15 -->
<!-- Previous wording — preserved for review
<span style="color: #c00000">**当前实验方案：** 四变量纯教师诊断已完成，下一步采用[八变量三层交互实验方案](../../experiments/spt_distillation/eight_variable_plan.md)。先用普通基线检查提升空间，再锁定容量并比较递归 SPT；附录 E 中四变量尚未执行的后续安排作为历史方案保留，不与新方案同时启动。</span>
-->

<span style="color: #c00000">**当前实验方案：** 八变量开发检查已完成，普通基线也已饱和。下一步采用[实验三：MFE 九模态湍流预测](../../experiments/spt_distillation/physical_benchmark_plan.md)，文献依据见[定向基准调研](../../experiments/spt_distillation/benchmark_literature_review.md)。先检验独立轨迹上的 SPT 结构收益，再加入连续节点监督和真实气象数据。主指标改为测试 nRMSE；绝对下降至少 0.020、相对下降至少 10% 才算明显收益。MFE 提前期 20 已通过普通基线检查，神经 TM 未通过密度验收，正式构树尚未开始。详见[运行报告](../../experiments/spt_distillation/mfe_development_report.md)。附录 B–E 与八变量方案中的旧安排保留为历史方案。</span>

<!-- Previous wording — preserved for review
深度预测模型能够利用多变量联合信息，但普通知识蒸馏主要约束最终输出，未显式传递变量之间的交互结构。本研究拟提出 SPT 引导的交互蒸馏，检验结构化的联合预测证据能否改善有限容量网络的样本效率与泛化能力。
-->

## <span style="color: #c00000">1. 研究问题</span>

<span style="color: #c00000">本研究提出 SPT 引导的交互蒸馏：把教师模型中“哪些变量需要联合起来预测”的信息，转成学生网络可学习的模块监督。核心假设是，在样本或容量受限时，这种监督比只匹配最终输出的普通蒸馏更有效。创新候选是共同干预下的节点概率证据与协同分割树的结合，预测收益仍须实验验证。</span>

<!-- Insertion — no previous wording -->

## <span style="color: #c00000">2. 教师从哪里来</span>

<!-- Previous wording — preserved for review
<span style="color: #c00000">Frozen Teacher 指训练完成后固定权重的预测器。合成实验直接使用已知概率通道；公开时间序列实验拟在训练集上训练能建模跨变量关系的 iTransformer，再冻结；气候实验复用 EISyn 已有的三份 UniCM 权重。EID 负责分析教师，不提供预训练教师。点预测模型还需用训练期残差构成固定概率通道，教师、校准与树构建均不能使用测试标签。</span>
-->

<span style="color: #c00000">教师是实验中固定的响应机制。离散实验使用已知概率表；当前 MFE 实验直接积分动力学方程取得未来输出，并为连续 EI 声明固定的分析测量噪声。后续 Jena 任务才在训练期学习预测器并冻结权重。EID 负责分析教师，不提供预训练教师；教师选择、校准和树构建均不能使用测试标签。原 iTransformer 与 UniCM–ORAS5 的准备路线保留在历史附录中。</span>

<!-- Previous wording — preserved for review
方法以冻结的概率教师为基础，在共同独立干预下，借助 EID 估计有效信息并构建协同分割树。对每个内部节点，计算两组输入联合与分别预测时的对数密度比；其期望等于该节点的 PEID 协同贡献。学生的单源与交互模块分别学习相应证据，经归一化形成预测分布，并结合真实标签联合训练。推理仅需原始输入和学生网络。
-->

## <span style="color: #c00000">3. 核心方法</span>

<span style="color: #c00000">对同一教师施加独立源块干预，以 EID 估计有效信息并构建 SPT。每个内部节点提供两组输入联合与分别预测的对数密度比，其期望等于相应 PEID 协同贡献。学生的单源模块与交互模块学习这些证据，经归一化输出概率预测，同时接受真实标签和普通蒸馏监督。部署时仅运行学生，不需要教师或真实未来值。</span>

<!-- Previous wording — preserved for review
研究先用可精确计算的合成通道验证分解与学习机制，再在气候预测中比较普通蒸馏、随机分组和已有协同先验校准。核心假设是：SPT 能组织出更易学习的交互模块。概率分解本身不保证预测提升，收益须在同容量、同查询预算的独立测试中成立。
-->

## <span style="color: #c00000">4. 如何验证</span>

<!-- Previous wording — preserved for review
<span style="color: #c00000">先在含噪 XOR 和嵌套逻辑通道中检验分解，再以 ETT 油温预测作为公开主基准，开展 Weather 气温迁移和 UniCM–ORAS5 气候案例验证。ETT 固定多变量输入、单目标输出，主设置为过去 96 步预测未来 96 步。对照包括同容量普通蒸馏、随机树与无节点监督消融，以及 DLinear、PatchTST、iTransformer、TimeXer；气候案例另比较已有 Ξ-Shapley 校准。</span>
-->

<!-- Previous wording — preserved for review
<span style="color: #c00000">四变量先导中，节点监督使同树学生的教师 KL 降低 10.4%，但完整方法未超过普通蒸馏与交叉树，各配对区间均包含零。精确复核发现：带噪标签使训练目标偏离真实教师；SPT 根节点留下四变量奇偶项，而当前网络未复用子节点计算。下一轮先分离标签噪声、节点监督和计算结构的作用，检验按 SPT 自下而上传递表征能否降低学习难度。</span>
-->

<!-- Previous wording — preserved for review
<span style="color: #c00000">按本次新增的实际变化门槛，四变量先导中完整方法相对各对照均为“基本不变”，未取得值得继续放大的预测收益。精确复核发现：带噪标签使训练目标偏离真实教师；SPT 根节点留下四变量奇偶项，而当前网络未复用子节点计算。下一轮先分离标签噪声、节点监督和计算结构的作用，检验按 SPT 自下而上传递表征能否带来达到门槛的收益。</span>
-->

<!-- Previous wording — preserved for review
<span style="color: #c00000">四变量纯教师诊断已接近拟合完成，主终点的预定比较均为“基本不变”。下一轮升级为八变量三层逻辑通道，先用充分训练的普通基线检查提升空间，再锁定总容量，比较并行与递归 SPT、匹配拓扑的随机树及普通深层 MLP。中心化节点监督作为公开的训练设置，并用无节点监督组单独消融。只有达到实际变化门槛，才讨论预测优势。</span>
-->

<span style="color: #c00000">四变量纯教师诊断和八变量开发检查均显示，全输入表拟合已缺乏足够提升空间。下一轮改为 MFE 九模态湍流的未见轨迹预测：用当前九个模态预测未来平均流模态，以方程提供固定教师输出，比较同容量普通网络、深层网络、SPT 递归学生和随机树。所有组共享自然训练样本和干预查询。首轮只检验结构分组的作用，不加入连续节点证据监督，也不据此宣称完整交互蒸馏已被验证。</span>

<!-- Previous wording — preserved for review
<span style="color: #c00000">主要评价预测误差、概率质量和计算成本。预设目标为相对充分选参的普通蒸馏降低至少 10% RMSE，并支持 SPT 优于随机树。只有教师、数据、容量和预算匹配的比较才能归因于本方法；已有气候测试结果仅作开发复现。详细获取流程、划分与判定标准见附录 B、C。</span>
-->

<!-- Previous wording — preserved for review
<span style="color: #c00000">仅在机制诊断支持结构收益后，进入 ETT 主基准及 Weather、UniCM–ORAS5 扩展，比较普通蒸馏、DLinear、PatchTST、iTransformer、TimeXer 与已有校准方法。原定 10% RMSE 改善仍是远期目标，不能用本轮 KL 的 10.4% 代替。教师来源和公开基准见附录 B、C；当前优先执行的诊断方案见附录 E。</span>
-->

<!-- Previous wording — preserved for review
<span style="color: #c00000">仅在机制诊断支持达到验收门槛的结构收益后，进入 ETT 主基准及 Weather、UniCM–ORAS5 扩展，比较普通蒸馏、DLinear、PatchTST、iTransformer、TimeXer 与已有校准方法。原定 10% RMSE 改善仍是远期目标，不能用教师 KL 的变化代替。教师来源和公开基准见附录 B、C；当前优先执行的诊断方案及实际收益门槛见附录 E。</span>
-->

<span style="color: #c00000">新协议以测试 nRMSE 为主，按独立轨迹评估泛化，保留三位小数；变化未同时达到绝对 0.020 和相对 10% 时报告“基本不变”。达到实际幅度且重复结果支持的结构收益出现后，再检验连续节点监督，并进入 Jena 真实气象观测；双尺度 Lorenz–96 与高维流场留作后续扩展。原 ETT、UniCM–ORAS5 及四变量 KL 规则保留为历史计划，当前执行顺序以实验三协议为准。</span>

<!-- Previous wording — preserved for review
![图 1｜方案概览。教师在共同干预下提供节点交互证据，SPT 组织学生模块；实线表示数据流，虚线表示训练监督。目标是提高预测能力，图中不表示已取得的实验结果。](assets/spt_interaction_distillation_architecture.png)
-->

![SPT 引导的交互蒸馏架构](/Users/yangmingzhe/Desktop/code/github/EID/docs/reports/assets/spt_interaction_distillation_architecture.png)

<!-- Previous wording — preserved for review
<span style="color: #c00000">图 1｜SPT 引导的交互蒸馏。Frozen teacher 为先训练、后固定的教师；共同干预和 TM 边缘化提供节点证据，SPT 组织学生的单源与交互模块。实线为数据流，虚线为训练监督。推理仅需学生；图示为拟议架构。</span>
-->

<span style="color: #c00000">图 1｜原始交互蒸馏框架。Frozen teacher 为固定教师；共同干预及边缘化提供节点证据。实线为数据流，虚线为训练监督。离散先导采用精确求和；图中学生尚未区分并行模块与附录 E 拟检验的递归模块，推理均只需学生。</span>

# 附录 A 数学定义与推导

## A.1 研究对象与共同分布

<!-- Previous wording — preserved for review
设输入包含 $d$ 个源块，记为 $\mathbf{x}=(\mathbf{x}_1,\ldots,\mathbf{x}_d)$，源集合为 $V=\{1,\ldots,d\}$。源块可以是单个变量，也可以是某一气候模态的完整历史。$Y$ 为固定目标与固定提前期的标量输出；扩展到向量目标时记为 $\mathbf{y}$，但首轮实验不同时扩大目标维度。教师给出概率质量函数或条件密度 $p_T(y\mid\mathbf{x})$。
-->

<span style="color: #c00000">设输入包含 $d$ 个源块，记为 $\mathbf{x}=(\mathbf{x}_1,\ldots,\mathbf{x}_d)$，源集合为 $V=\{1,\ldots,d\}$。源块可以是单个变量，也可以是某一气候模态的完整历史。$Y$ 为固定目标与固定提前期的标量输出。多步基准逐提前期应用本附录的标量构造，再组合各步预测；向量记为 $\mathbf{y}$，不据此声称已建模未来轨迹的联合依赖。教师给出概率质量函数或条件密度 $p_T(y\mid\mathbf{x})$。</span>


所有计算共用干预分布与响应通道

$$
q(\mathbf{x})=\prod_{i=1}^{d}q_i(\mathbf{x}_i),\qquad
P_T(\mathbf{x},y)=q(\mathbf{x})p_T(y\mid\mathbf{x}). \tag{A1}
$$

与当前 PEID 约定一致，$q_i$ 应来自预先声明的最大熵约束：有限支撑上的均匀分布，或给定矩约束的分布。采用独立经验历史块时，最大熵范围仅是登记的离散历史集合，不是整个连续空间。源块之间独立，块内时间结构可以保留。

对 $A\subseteq V$，将未保留的源按同一分布边缘化，定义

$$
p_A(y\mid\mathbf{x}_A)
=\int p_T(y\mid\mathbf{x}_A,\mathbf{x}_{V\setminus A})
\prod_{i\notin A}q_i(\mathbf{x}_i)\,d\mathbf{x}_{V\setminus A},
\qquad p_0(y)=p_{\varnothing}(y). \tag{A2}
$$

离散情形用求和代替积分。下文假设相关密度在所讨论的支撑上为正，所需对数比可积。连续确定性教师必须通过有依据的响应噪声构成概率通道，或者直接使用经校准的概率预测器；不得依靠任意极小噪声制造信息增益。

采用自然对数，定义

$$
EI_T(A\to Y)
=\mathbb E_{P_T}\!\left[\log\frac{p_A(Y\mid\mathbf{x}_A)}{p_0(Y)}\right],
\qquad
\Xi_T(A\to Y)=EI_T(A\to Y)-\sum_{i\in A}EI_T(\{i\}\to Y). \tag{A3}
$$

信息单位为 nats。式（A1）描述对教师通道的干预，不能仅凭教师在观测数据上预测准确就将其解释为真实系统的已识别因果机制。观测训练分布 $p_D(\mathbf{x},y)$ 与 $P_T$ 必须分别记录。

## A.2 SPT 节点及样本级交互证据

保持目标、提前期、干预和估计协议不变，标准 SPT 对每个非单源节点 $A$ 选择

$$
(L_A,R_A)\in\mathop{\arg\max}_{L\dot\cup R=A}
\{\Xi_T(L\to Y)+\Xi_T(R\to Y)\}. \tag{A4}
$$

其节点贡献是

$$
s_v=EI_T(A\to Y)-EI_T(L_A\to Y)-EI_T(R_A\to Y)
=\Xi_T(A\to Y)-\Xi_T(L_A\to Y)-\Xi_T(R_A\to Y). \tag{A5}
$$

式（A4）等价于最小化本节点的剩余协同，随后递归至单源叶节点。它不是最大化树根 Syn，也不是对全部树形做全局预测误差优化。

**定义 1（节点交互证据）。** 对分裂 $A=L\dot\cup R$，定义

$$
r_v(\mathbf{x}_A,y)
=\log\frac{p_A(y\mid\mathbf{x}_A)p_0(y)}
{p_L(y\mid\mathbf{x}_L)p_R(y\mid\mathbf{x}_R)}. \tag{A6}
$$

该量描述给定输出 $y$ 的联合预测证据，取值可正可负。它不是新的非负信息指标，也不是一个样本上的纯阶 PID 原子。

**命题 1（期望与 PEID 节点贡献一致）。** 在式（A1）—（A3）的条件下，

$$
\mathbb E_{P_T}[r_v(\mathbf{x}_A,Y)]
=s_v
=I_{P_T}(\mathbf{x}_L;\mathbf{x}_R\mid Y)\geq 0. \tag{A7}
$$

**证明。** 将式（A6）展开为三个相对于 $p_0$ 的对数密度比，取共同联合分布下的期望，得到式（A5）。一般恒等式为

$$
I(\mathbf{x}_L,\mathbf{x}_R;Y)-I(\mathbf{x}_L;Y)-I(\mathbf{x}_R;Y)
=I(\mathbf{x}_L;\mathbf{x}_R\mid Y)-I(\mathbf{x}_L;\mathbf{x}_R). \tag{A8}
$$

式（A1）使最后一项为零，故命题成立。非负性约束针对期望 $s_v$，不能用于裁剪负的 $r_v$。在不独立的观测分布下，式（A8）的最后一项通常不为零，不能直接沿用式（A7）的非负结论。$\square$

## A.3 整体预测分布的树分解

定义单源证据 $u_i(\mathbf{x}_i,y)=\log[p_{\{i\}}(y\mid\mathbf{x}_i)/p_0(y)]$。设 $\mathcal I(\mathcal T)$ 是具有全部 $d$ 个单源叶节点的二叉树的内部节点集合。

**命题 2（精确重构）。** 使用式（A2）给出的共同条件分布，有

$$
\log p_T(y\mid\mathbf{x})
=\log p_0(y)+\sum_{i=1}^{d}u_i(\mathbf{x}_i,y)
+\sum_{v\in\mathcal I(\mathcal T)}r_v(\mathbf{x}_{A_v},y). \tag{A9}
$$

**证明。** 对全部内部节点求和时，每个非根内部节点的 $\log p_A$ 在其自身项中出现一次正号，在父节点项中出现一次负号，彼此抵消。根项保留 $\log p_V$，所有叶项保留负的 $\log p_{\{i\}}$。内部节点共 $d-1$ 个，故

$$
\sum_{v\in\mathcal I(\mathcal T)}r_v
=\log p_V-\sum_i\log p_{\{i\}}+(d-1)\log p_0. \tag{A10}
$$

加入单源项和基准项即得式（A9）。再对式（A10）取期望，得到 $\sum_v s_v=\Xi_T(V\to Y)$，与 SPT 的信息闭合一致。$\square$

式（A9）对任意满足条件的二叉树都成立，并不依赖它是否由 SPT 选出。每棵树有 $d-1$ 个内部节点，但节点函数仍可能依赖高维输入；因此，节点数为线性量级不意味着估计、搜索或学习成本也是线性量级。SPT 能否改善有限容量模块的可学习性，是本研究需要验证的假设。

## A.4 学生模型及归一化

令学生分别近似 $u_i$ 和 $r_v$，记为 $\widehat u_{i,\boldsymbol{\theta}}$ 和 $\widehat r_{v,\boldsymbol{\theta}}$。固定教师基准分布 $p_0$，定义

$$
g_{\boldsymbol{\theta}}(\mathbf{x},y)
=\log p_0(y)+\sum_i\widehat u_{i,\boldsymbol{\theta}}(\mathbf{x}_i,y)
+\sum_v\widehat r_{v,\boldsymbol{\theta}}(\mathbf{x}_{A_v},y),
\qquad
p_{\boldsymbol{\theta}}(y\mid\mathbf{x})=\frac{\exp g_{\boldsymbol{\theta}}(\mathbf{x},y)}{Z_{\boldsymbol{\theta}}(\mathbf{x})}. \tag{A11}
$$

分类任务中，$Z_{\boldsymbol{\theta}}$ 是所有类别上指数分数之和，可以精确求得。首轮二分类网络每个模块输出两个分数，所有类别均参与节点监督，避免只监督真实或采样类别而忽略归一化所需的其他类别。

连续任务中，$Z_{\boldsymbol{\theta}}=\int\exp g_{\boldsymbol{\theta}}(\mathbf{x},y)dy$ 必须有限。首轮仅预测单个标准化标量，采用有效的基准密度与有界模块输出；其有限上下界保证积分存在，再用一维数值积分计算归一化。输出界限属于学生函数类的容量约束，不裁剪教师的 $r_v$，也不改变 Syn 容差。逐步放宽界限并增加积分精度，检验结果是否稳定。若归一化成本不可接受，则先报告离散验证，不把未归一化分数作为连续概率预测。

## A.5 近似误差能保证什么

**命题 3（条件对数损失上界）。** 固定输入 $\mathbf{x}$。若学生总分数满足

$$
|g_{\boldsymbol{\theta}}(\mathbf{x},y)-\log p_T(y\mid\mathbf{x})|\leq\epsilon(\mathbf{x})
\quad\text{对所有支撑内的 }y\text{ 成立}, \tag{A12}
$$

则

$$
\left|\log\frac{p_{\boldsymbol{\theta}}(y\mid\mathbf{x})}{p_T(y\mid\mathbf{x})}\right|
\leq2\epsilon(\mathbf{x}),\qquad
\mathrm{KL}\!\left(p_T(\cdot\mid\mathbf{x})\Vert p_{\boldsymbol{\theta}}(\cdot\mid\mathbf{x})\right)
\leq2\epsilon(\mathbf{x}). \tag{A13}
$$

**证明。** 由式（A12），$e^{-\epsilon}p_T\leq e^{g_{\boldsymbol{\theta}}}\leq e^{\epsilon}p_T$。积分后得到 $e^{-\epsilon}\leq Z_{\boldsymbol{\theta}}\leq e^{\epsilon}$，即 $|\log Z_{\boldsymbol{\theta}}|\leq\epsilon$。将其与分数误差相加即得第一式，对 $p_T$ 取期望得到第二式。各单源与节点模块的一致误差之和可作为 $\epsilon$ 的一个上界。$\square$

该上界说明准确学习模块足以逼近教师，并不证明有限样本的均方匹配损失能够控制一致误差，也不证明学生优于教师或普通蒸馏。若教师自身的真实预测误差较大，精确蒸馏仍可能传递错误。节点 Syn 的大小亦不能直接替代式（A12）的函数近似误差。

# 附录 B 学习算法与实现协议

<!-- Insertion — no previous wording -->

## <span style="color: #c00000">B.1 教师的来源、训练与冻结</span>

<span style="color: #c00000">“教师”是提供目标概率的模型角色，“冻结”是学生训练期间不再更新教师的协议。本研究不依赖一个现成的通用基础模型。EID 0.3.0 接收用户提供的模型或通道，并不包含 iTransformer、UniCM 的预训练权重。</span>

| <span style="color: #c00000">实验</span> | <span style="color: #c00000">教师从哪里获得</span> | <span style="color: #c00000">是否另行训练</span> | <span style="color: #c00000">本次核实状态</span> |
|---|---|---|---|
| <span style="color: #c00000">精确机制</span> | <span style="color: #c00000">附录 C.2 的已知含噪逻辑通道</span> | <span style="color: #c00000">不训练，直接计算真实概率</span> | <span style="color: #c00000">生成机制已定义，实验尚未执行</span> |
| <span style="color: #c00000">ETT / Weather</span> | <span style="color: #c00000">使用 iTransformer 作者实现，在对应训练区间拟合</span> | <span style="color: #c00000">每数据集、任务和预测长度训练一次；冻结后供所有学生共享</span> | <span style="color: #c00000">官方代码与数据入口已核对，尚未训练教师</span> |
| <span style="color: #c00000">气候案例</span> | <span style="color: #c00000">EISyn 本地 UniCM 的 Seed 1、2、3 权重</span> | <span style="color: #c00000">复用既有权重，本阶段不微调</span> | <span style="color: #c00000">三个文件存在，已记录指纹；公开权重下载地址尚未确认</span> |

<span style="color: #c00000">**公开基准的获取流程。** 从 [iTransformer 官方仓库](https://github.com/thuml/iTransformer) 固定代码版本，按 C.4 的数据划分训练，依据验证集 MSE 选择配置和停止轮次，然后冻结。iTransformer 的变量间注意力适合检验跨源信息迁移；PatchTST 原始通道独立版本作为预测基线，不作为本研究的默认交互教师。教师采用作者配置附近的有限验证搜索，学生使用较小的容量，不能仅凭参数更多就认定教师更强。教师、强预测基线及同容量无蒸馏学生的验证与测试性能均单独报告。[9–11]</span>

<span style="color: #c00000">**点预测怎样成为概率教师。** 第一版固定采用每个目标和提前期的高斯残差通道：$p_T(y\mid\mathbf{x})=\mathcal N(y;f_T(\mathbf{x})+b_h,\sigma_h^2)$。$f_T$ 是已训练的点预测器，$h$ 为提前期，$b_h$ 与 $\sigma_h>0$ 由训练区间内的时间顺序交叉拟合残差估计。各折只使用更早的数据拟合预测器，清除跨越拟合与残差评估边界的目标窗口；最终教师在完整训练区间重训。各折配置、残差模型和最终教师均在读取测试标签前固定。这个同方差近似提供可比较的概率通道；需用验证集检查覆盖率、CRPS 和 NLL。若近似明显失准，先按预登记方案改进所有组共用的通道，再冻结实验，不能只替完整方法优化噪声。</span>

<span style="color: #c00000">**UniCM 的具体入口。** 现有加载脚本为 `EISyn/scripts/unicm_peid_syn_analysis.py`，权重定位模式为 `EISyn/data/UniCM-checkpoint/src/experiments/*Seed{1,2,3}/model_save/model_best.pkl`。截至本次核对，三个文件各为 15,129,275 字节，SHA-256 前 12 位依次为 `b6ee7f73e0b38`、`2d43bc75d710`、`8a11ddb98d1e`。加载器严格匹配模型结构并切换到评估模式；本方案还显式关闭参数梯度，在推理模式下查询。补充材料 S10.1.2 记载原 UniCM 使用 CMIP6 模拟预训练，当前分析复用权重而不重新优化。这里据此说明模型背景，不将本地文件存在视为公开分发来源已经确认。[5, 14]</span>

<span style="color: #c00000">**冻结哪些内容。** 权重、预处理、概率校准、干预分布和 SPT 均在学生训练前固定；关闭 dropout 等训练随机性，禁止蒸馏梯度回流教师。气候试验先分别使用三份权重形成配对结果，再报告跨教师变异，不把“三个种子”自动当成概率分布。一次教师训练与信号预计算可以供多组学生复用，但其成本须计入总投入。</span>

<span style="color: #c00000">**样本效率的两种含义。** 主实验让教师和学生使用同一训练集。低样本扩展另分两种设置：教师与学生都仅见 10%、25%、100% 的登记训练样本，检验相同数据预算；或教师固定用完整训练集、学生只见其中一部分标签，检验借助额外教师知识的迁移。两者分别报告，后一种不能表述为端到端标签需求同幅下降。改变样本预算时，预处理、残差校准和树构建的可用数据也必须服从相应设置。</span>

## <span style="color: #c00000">B.2 训练目标</span>

真实数据监督采用适当的概率评分规则。分类首选负对数似然，连续任务同时记录负对数似然、CRPS 和点预测误差。记

$$
\mathcal L_{\mathrm{sup}}=-\mathbb E_{p_D}\log p_{\boldsymbol{\theta}}(Y\mid\mathbf{x}),\qquad
\mathcal L_{\mathrm{KD}}=\mathbb E_{q}\mathrm{KL}(p_T(\cdot\mid\mathbf{x})\Vert p_{\boldsymbol{\theta}}(\cdot\mid\mathbf{x})). \tag{B1}
$$

在 $K$ 类任务中，对全部类别等权匹配教师证据，避免罕见类别完全失去监督：

$$
\mathcal L_{\mathrm{node}}
=\mathbb E_q\frac{1}{K}\sum_{y=1}^{K}\left[
\frac{1}{d}\sum_i(\widehat u_{i,\boldsymbol{\theta}}-u_i)^2
+\frac{1}{d-1}\sum_v(\widehat r_{v,\boldsymbol{\theta}}-r_v)^2\right]. \tag{B2}
$$

式（B2）适用于 $d\geq2$，其量纲为 nats 的平方。所有函数在相应输入和同一类别处求值。总目标为

$$
\mathcal L=\mathcal L_{\mathrm{sup}}
+\lambda_{\mathrm{KD}}\mathcal L_{\mathrm{KD}}
+\lambda_{\mathrm{node}}\mathcal L_{\mathrm{node}}. \tag{B3}
$$

首轮不以 Syn 作为额外乘法权重，不同时引入树筛选、容量分配和样本重加权，以便识别节点监督的独立作用。损失系数与教师固定，学生通过自动微分训练；不要求对 EID 的树搜索求导。

连续输出的节点匹配使用覆盖教师输出和基准密度的共同提议分布，例如 $h(y\mid\mathbf{x})=[p_T(y\mid\mathbf{x})+p_0(y)]/2$。直接在 $h$ 下定义平方误差目标，不将其冒称为 $P_T$ 下的期望。提高目标积分点数检查稳定性；计算 Syn 时仍按式（A7）的共同联合分布取期望，不能把两个期望混用。

## <span style="color: #c00000">B.3 数据流与网络约束</span>

1. 在训练区间拟合教师和全部前处理；留出验证区间选择设置，测试区间不进入教师校准、树构建或选参。
2. 登记源块、目标、提前期、干预支撑与响应噪声。产生共同干预样本，调用 EID 构建 SPT；计算所有候选切分时使用相同通道和一致边缘化协议。
3. 对选定树生成单源和节点训练信号。保存教师、数据、干预和估计配置的指纹，缓存可复用的密度比及诊断。
4. 每个单源模块只读本源块；每个交互模块只读节点对应的源集合。首轮使用相同深度的模块，按输入维度分配宽度，使整个学生的参数量与基线匹配。
5. 在真实监督、普通蒸馏和节点匹配下联合训练。主实验固定损失权重；逐步减弱节点监督仅作为独立消融，不与主方法效果合并解释。
6. 推理只保留原始输入、学生模块与归一化输出。模块接收候选输出值或类别索引，不接收待预测样本的真实标签。

共享编码器若跨越了登记的源块边界，可能让单源模块暗中获取其他变量，因此首轮不采用跨源共享编码。允许各源独立编码；若降维，转换必须只由训练数据拟合并固定，结果解释也相应限定于该表征。

## <span style="color: #c00000">B.4 与 EID 0.3.0 的衔接</span>

现有库提供模型干预、源分组、EI/Ξ、SPT 与数值诊断。神经 TM 的内部共享通道及共同 Sobol 边缘化可作为节点信号的实现基础，但公共接口尚未提供完整的节点蒸馏训练器。原型应置于实验目录，不把领域模型、权重或训练编排放入 `src/eid`。

连续 EI 优先采用 TM。低维实验使用多项式 TM 与精确或高精度参考交叉核对；用于概率证据重构的条件密度必须从一个共享通道导出。不能将分别拟合、彼此不一致的子集密度拼成式（A9），再声称精确闭合。共享神经 TM 的拟合误差和边缘积分误差应分别报告。

离散小规模通道优先穷举。有限样本 EI 的默认大节点搜索保持谱候选策略；显式使用 Queyranne 时，需检查小节点的穷举一致性及估计目标的次模性诊断，不能将解析通道下的保证直接转移到有噪声的 EI 表。SPT 全树仍是逐节点递归选择。

数值协议预先声明：精确离散路径容差为 $10^{-10}$ nats；连续先导路径暂定 $10^{-3}$ nats，并用零协同参考通道和独立数值重复校准精度。任一 Syn 低于负容差即停止该次树与下游训练，报告最小值、阈值和受影响数量；容差内的负估计保留原值并计数。若精度不足，应增加样本或改进估计，不在看到最终比较后放宽容差。样本级 $r_v$ 的负值不使用这条容差规则。

# 附录 C 实验设计与判定标准

## C.1 假设、实验单位与主要比较

**H1：节点监督有效。** 在相同树、容量、教师查询与训练预算下，增加式（B2）能够改善独立测试预测。

**H2：SPT 的组织有效。** 在相同模块规模与节点监督下，SPT 比随机分组或观测相似性分组取得更低测试误差。

**H3：收益具有条件性。** 联合依赖明显且学生容量有限时，收益较大；单源可预测或模型容量充足时，收益可能减弱。H3 属于交互效应假设，不能用两个各自显著与不显著的结果代替直接比较。

合成实验的独立重复单位是新生成的机制或数据集，学生初始化是其内部重复。真实时间序列的时间块是预测不确定性的单位；不同训练种子描述优化波动，不把同一数据集的种子当作独立现实系统。共享数据划分、教师、干预样本与训练样本顺序，保存实际配对索引。

## C.2 第一阶段：精确通道的机制验证

令 $d=8$，每个源为独立均匀二元变量，目标为带 10% 独立翻转噪声的二元输出。全部 256 个输入状态可枚举，教师使用已知概率通道；以精确子集边缘化构建 EI 表，隔离密度估计误差。设置三类机制：

- **单源对照：** $Y=X_1\oplus N$。无关源不应带来稳定的结构蒸馏收益。
- **联合依赖：** $Y=(X_1\oplus X_2)\oplus N$。两个源缺一不可。
- **嵌套混合：** $Y=[(X_1\oplus X_2)\land(X_3\lor X_4)]\oplus N$。其余源为干扰项。逻辑表达式仅用于生成数据；不把表达式树直接当成 SPT 真值。

另加入线性加噪连续通道作为边界检查：函数加性并不意味着 PEID Syn 必然为零，不能用“没有乘积项”判断信息协同为零。独立逐坐标输出通道可作为真正的零跨块协同数值对照。

真实监督样本数取 $n\in\{64,256,1024\}$。每条件采用 10 个数据随机种子，每个数据集配对 3 个学生初始化；这是先导重复配置，不是功效充分性的结论。固定一次 256 状态的教师概率查询，所有蒸馏方法使用相同状态和概率；新增计算成本另行记录。主要指标为相对于精确通道的期望对数损失差，辅助指标为 Brier 分数和准确率。

分布变化实验保持 $p_T(y\mid\mathbf{x})$ 不变，仅改变训练和测试输入的联合频率，检验组合稀缺条件下的学习。干预分布仍固定为独立均匀。受控的已知通道支持所有组合；真实任务不能据此假定教师对未见组合同样可靠。

机制阶段先检查式（A7）、（A9）的数值闭合，再比较预测。完美拟合教师的任意树均能重构，因此应报告有限容量条件下的模块误差、联合预测误差和查询成本，不能以闭合正确代替 H1/H2 的证据。

## C.3 对照与消融布局

核心采用“树的来源 × 节点监督”的 $2\times2$ 布局。每棵随机树保留 SPT 的拓扑形状和每个节点的源数，通过叶标签置换破坏分组；使用预先固定的 5 个置换并报告全部结果，不挑选最差随机树。

| 组别 | 树与结构 | 训练监督 | 所检验的效应 |
|---|---|---|---|
| B0 | 同容量普通 MLP 或预测器 | 真实标签 | 无蒸馏基线 |
| B1 | 与 B0 相同 | 真实标签＋输出 KD | 普通蒸馏收益 |
| F00 | 随机树模块 | 真实标签＋输出 KD | 模块结构对照 |
| F01 | 同一随机树模块 | 再加节点监督 | 任意树的分解监督收益 |
| F10 | SPT 模块 | 真实标签＋输出 KD | SPT 结构收益 |
| F11 | 同一 SPT 模块 | 再加节点监督 | 完整方法 |

<!-- Previous wording — preserved for review
预先报告 F11−F10、F11−F01，以及两种树下节点监督效应之差。增加按相关性或互信息聚类的树作为结构对照。正式扩展时加入 RID、已有 Ξ-Shapley 校准，以及适配任务的交互网络；如果适配改变原方法，必须披露，不能仅复用方法名称。
-->

<span style="color: #c00000">预先报告 F11−F10、F11−F01，以及两种树下节点监督效应之差。增加按训练集相关性或互信息聚类的树作为结构对照。B0、B1 与各树模型使用相同的概率输出族、基准密度和真实标签损失，避免把输出头或损失函数的差异归为节点监督的作用。</span>

| <span style="color: #c00000">对标层次</span> | <span style="color: #c00000">必须报告的方法</span> | <span style="color: #c00000">用途与比较口径</span> |
|---|---|---|
| <span style="color: #c00000">最低预测参照</span> | <span style="color: #c00000">持续性预测、日周期季节朴素预测、多变量线性回归</span> | <span style="color: #c00000">判断是否超过简单时序规律；季节长度按数据频率固定</span> |
| <span style="color: #c00000">实际预测能力</span> | <span style="color: #c00000">DLinear、PatchTST、iTransformer、TimeXer</span> | <span style="color: #c00000">作者实现，同数据、目标、历史和预测长度重训；报告精度与资源，不能直接抄用论文不同任务的数字</span> |
| <span style="color: #c00000">方法归因</span> | <span style="color: #c00000">B0、B1、F00、F01、F10、F11，相关性 / MI 树</span> | <span style="color: #c00000">同教师、同学生容量、同查询预算，区分结构和监督作用</span> |
| <span style="color: #c00000">信息分解近邻</span> | <span style="color: #c00000">RID</span> | <span style="color: #c00000">优先在分类合成任务依照原文目标适配；回归扩展须另标“RID 适配版”，不冒称原版复现</span> |
| <span style="color: #c00000">既有成果</span> | <span style="color: #c00000">Frozen UniCM、Uniform ridge、Ξ-Shapley ridge</span> | <span style="color: #c00000">气候案例比较；Uniform 与 Ξ 各自使用相同验证搜索预算，不沿用只为 Ξ 选出的惩罚强度</span> |

<span style="color: #c00000">DLinear 提供分解后线性预测参照，PatchTST 提供通道独立的深度预测参照，iTransformer 与 TimeXer 提供显式利用变量关系的参照。[9–12] 原版 DLinear / PatchTST 在 MS 设置中可能主要利用目标自身历史，应保留其原定义，同时以多变量线性回归和跨变量 Transformer 防止基线只覆盖较弱的信息访问方式。普通点预测基线只参加点误差比较；如比较概率质量，必须另配统一的训练期残差校准，明确这是新增适配。RID 的完整复现需要进一步核对全文和代码；I²MoE、HNAM 目前作为相关工作，未把未经验证的时序改造列入主结果表。</span>


相同学生容量的参数差异控制在 5% 内，记录实际推理 FLOPs、内存与延迟。主比较固定训练更新次数、教师原始查询数及验证搜索次数，另报告包括 EID、边缘化和信号预计算在内的总时间。补充相同总计算预算的比较，避免把额外离线开销忽略为“免费”。

<!-- Previous wording — preserved for review: 首轮优化器采用 AdamW，批量 64， -->
<span style="color: #c00000">合成原型及容量匹配学生的初始优化器采用 AdamW，批量 64，</span>学习率候选 $\{10^{-3},3\times10^{-4}\}$，训练上限 200 个 epoch，验证早停耐心值 20。各方法最多 12 次预先登记的验证试验；蒸馏权重覆盖 $\lambda_{\mathrm{KD}}\in\{0.1,1\}$、$\lambda_{\mathrm{node}}\in\{0.01,0.1,1\}$，普通 KD 用等量预算探索其适用参数。隐藏层深度固定为 2，以两档学生总参数预算检验 H3。实际运行前完成参数计数与预算表，先导结果不得用于选择最终测试划分。

<!-- Insertion — no previous wording -->

## <span style="color: #c00000">C.4 公开基准：任务、划分与评价</span>

### <span style="color: #c00000">C.4.1 数据与任务矩阵</span>

<span style="color: #c00000">公开主基准选择 ETT-small：源数为 7，既能测试跨变量预测，又允许穷举 $2^7=128$ 个源子集作为树搜索核对。低源数不等于低输入维度，历史窗口仍可能使 TM 拟合和边缘积分昂贵。Weather 用于跨领域扩展，气候案例用于衔接已有成果；不同时启动高维 Electricity、Traffic 全量实验。</span>

| <span style="color: #c00000">层次与数据</span> | <span style="color: #c00000">输入、目标与频率</span> | <span style="color: #c00000">预登记设置</span> | <span style="color: #c00000">主要用途</span> |
|---|---|---|---|
| <span style="color: #c00000">公开主基准：ETTh1</span> | <span style="color: #c00000">6 个负荷变量及 OT 历史；预测 OT 油温，小时级</span> | <span style="color: #c00000">MS，历史 $L=96$，未来长度 $H=96$ 为主；$H=192,336,720$ 为次</span> | <span style="color: #c00000">确认节点监督和 SPT 是否改善预测</span> |
| <span style="color: #c00000">同领域复现：ETTh2</span> | <span style="color: #c00000">与 ETTh1 同字段，另一站点</span> | <span style="color: #c00000">同上，单独训练与评价</span> | <span style="color: #c00000">检查结论是否只依赖一个站点</span> |
| <span style="color: #c00000">采样频率扩展：ETTm1、ETTm2</span> | <span style="color: #c00000">同系列 15 分钟记录</span> | <span style="color: #c00000">$L=96$，$H=96,192,336,720$</span> | <span style="color: #c00000">检查时间分辨率敏感性；不当作四个独立物理系统</span> |
| <span style="color: #c00000">跨领域扩展：Weather 2020</span> | <span style="color: #c00000">21 个气象变量，10 分钟记录；目标为气温列</span> | <span style="color: #c00000">MS，$L=96$，先 $H=96$，再扩展长度</span> | <span style="color: #c00000">检查气象变量联合预测中的迁移性</span> |
| <span style="color: #c00000">既有案例：UniCM–ORAS5</span> | <span style="color: #c00000">11 个模态各 12 个月历史；ENSO 标量</span> | <span style="color: #c00000">提前 1、8、24 个月，8 个月为主</span> | <span style="color: #c00000">与既有 Ξ-Shapley 校准比较；见 C.5</span> |

<span style="color: #c00000">ETT 来源为 [ETDataset 作者仓库](https://github.com/zhouhaoyi/ETDataset)，7 个数值字段包含 OT。[10] Weather 采用作者基准包中的 2020 年版本，并以 [MPI-BGC 原始数据站](https://www.bgc-jena.mpg.de/wetter/)核对来源，不把其他年份的 Jena 数据直接替代为同一基准。[9, 13] 本次核实了来源与加载协议，尚未下载和清点用于实验的数据快照；运行前保存数据文件哈希、时间范围、缺失值处理和列顺序。</span>

### <span style="color: #c00000">C.4.2 固定切分，避免任务错配</span>

<span style="color: #c00000">ETT 按作者加载器使用前 12、随后 4、再随后 4 个“30 日月”等长区间，分别对应训练、验证、测试；小时数据边界为 8,640、11,520、14,400 行，15 分钟版乘以 4。验证和测试窗口可以读取边界前的已知历史，预测目标必须全部落入所属区间。Weather 沿用通用加载器的时间顺序 70% / 10% / 20% 划分。标准化仅拟合训练区间，测试期不重训、不重新校准。[9, 10]</span>

<span style="color: #c00000">主任务登记为 MS：多变量输入、单变量整段预测。ETT 目标固定 OT，Weather 目标固定气温 `T (degC)`，实际文件列名须核对并显式映射；使用“最后一列为目标”的实现时，先统一重排列顺序。未来真实外生变量不可用。主比较不输入日历协变量，各模型保持一致；加入日历信息另作条件化扩展，避免未登记的共同源破坏式（A1）的解释。这些是本研究固定的基准设置，不能与多变量输出的 M 任务或使用不同输入特征的排行榜数字直接比较。</span>

<span style="color: #c00000">对未来 $H$ 步，分别建立标量通道 $p_{T,h}$ 和对应的树，预测覆盖全部 $h=1,\ldots,H$，不能只评分第 $H$ 个点。允许跨提前期共享只读取本源的编码器，节点监督仍对应各自的目标与树。各步概率密度分别归一化；如将其乘积写作轨迹模型，应明确这是条件独立近似。参数量、预计算时间与教师查询按整个 $H$ 步系统统计，不以单个预测头的开销冒充整体开销。首个数值试跑可只检查少数提前期，但其结果不进入完整基准表。</span>

### <span style="color: #c00000">C.4.3 指标、预算和汇总</span>

<span style="color: #c00000">点预测使用学生概率分布的均值。主要公开基准指标为训练标准化尺度上的 MSE，并报告 MAE 与 RMSE；对全部测试预测起点和全部 $H$ 步等权评分。附原量纲误差便于理解。概率质量报告逐步 CRPS、边缘 NLL 和 90% 区间覆盖率，不称为完整联合轨迹似然。每个数据集、预测长度单独列结果，整体汇总先算各任务相对基线的变化，再等权平均，不能把不同频率、不同量纲的误差直接混加。</span>

<span style="color: #c00000">容量匹配实验设学生总参数量约为教师的 1/8 与 1/4，两档预算分别比较，组内参数差不超过 5%。实际可行宽度由运行前参数计数确定；未达到预算则先调整设计，不在事后隐去差异。核心各组配对 5 个训练种子，共享教师与干预缓存；跨教师稳健性另用 3 个教师种子，不能只选产生最大收益的一份教师。</span>

<span style="color: #c00000">普通 KD 至少包含相同观测样本上的输出蒸馏，以及使用同一干预缓存的输出蒸馏，分别回答实用收益和额外干预查询的影响。方法效应的归因以后一种为主。匹配的预测器与树模型各有 12 次验证试验，基线可搜索本方法适用的学习率、宽度或正则化，不强迫所有模型用同一套最优参数。公开预测骨干优先使用作者配置并在同等调参预算内调整。核心归因表固定学生容量、更新上限和原始教师查询预算；实践比较表另允许作者常用容量，展示误差—参数量—推理延迟关系。</span>

<span style="color: #c00000">公开数据和官方实现并不自动保证公平比较。模型版本、输入变量、归一化、训练样本、历史长度、预测长度、早停、教师训练成本、TM 拟合与边缘化成本均纳入记录。只有普通 KD 和随机树对照均成立，才能把提升归于所提出的结构监督。</span>

## <span style="color: #c00000">C.5 气候案例：衔接已有成果</span>

<!-- Previous wording — preserved for review
首个真实任务接续冻结 UniCM 的 11 个气候模态输入，每个源为完整 12 个月历史。先固定 ENSO 单一输出，分别分析 1、8、24 个月提前期，以 8 个月为主要提前期；该选择基于已有研究，不能视为与此前分析无关的新假设。各提前期独立固定目标、通道和树，不把不同目标的节点值混合训练。
-->

<span style="color: #c00000">气候案例接续冻结 UniCM 的 11 个气候模态输入，每个源为完整 12 个月历史。先固定 ENSO 单一输出，分别分析 1、8、24 个月提前期，以 8 个月为主要提前期；该选择基于已有研究，不能视为与此前分析无关的新假设。各提前期独立固定目标、通道和树，不把不同目标的节点值混合训练。</span>


若沿用已有 ORAS5 1980—2018 数据，校准拟合发行日期为 1980—2001 年，验证为 2004—2006 年，测试为 2009—2016 年；24 个月目标间隔的处理沿用原稿。该测试区间已有公开于当前研究过程的结果，因此只能作为开发复现集，不能再次称为全新未触碰测试。正式确认需冻结方案后使用此前未用于方法设计的新增时段或独立资料；可用性尚需核实，未取得前不作确认性外推。

<!-- Previous wording — preserved for review
教师概率通道优先使用已有概率输出；若模型只提供点预测，则在拟合区间内部按时间交叉拟合残差模型，固定噪声与校准方式，明确这一模型通道近似。全部方法使用同一教师及残差模型，不能为完整方法单独降低响应噪声。源和目标标准化、历史编码、输出基准密度均只由拟合数据确定。
-->

<span style="color: #c00000">UniCM 的加载、冻结与概率化见 B.1。已预训练且未在 ORAS5 拟合期优化的权重，可直接在 ORAS5 拟合区间估计残差；如新增可训练校准器，仍须在该区间内按时间交叉拟合。全部方法使用同一教师及残差通道，不能为完整方法单独降低响应噪声。源和目标标准化、历史编码、输出基准密度均只由拟合数据确定。</span>


连续路径优先共同 TM 通道。干预支撑须同时满足明确的最大熵约束及教师可靠性检查；利用输入覆盖度、教师间分歧和可获得的独立数据评估可用范围。教师分歧小并不证明可靠。不得事后按高 Syn 挑选支撑，也不能任意拒绝独立样本后继续声称干预仍保持乘积分布。若干预支持无法辩护，应缩小到可验证的源块和支撑，并将结论限定为模型知识迁移。

<!-- Previous wording — preserved for review
主要指标为 fit-period 标准差归一化的 RMSE；概率指标为 CRPS 和负对数似然，另报告 ACC。不同指标不互相替代。交通近期、日周期和周周期预测仅在气候先导支持 H1/H2 后启动，作为跨任务验证，而非增加寻找阳性结果的机会。
-->

<span style="color: #c00000">气候主要指标为 fit-period 标准差归一化的 RMSE，概率指标为 CRPS 和负对数似然，另报告 ACC。与既有七模态、24 提前期的 10.65% 结果比较时，必须另做同一 7×24 范围的复现；ENSO 单目标结果不能替代该汇总。交通近期、日周期和周周期任务暂不列入本轮主基准，待公开基准支持 H1/H2 后再另行登记。</span>


## <span style="color: #c00000">C.6 不确定性、成功标准与停止条件</span>

<!-- Previous wording — preserved for review
合成实验先在每个数据种子内部平均初始化差，再对数据种子进行配对区间估计；对于多个机制分别报告结果。时间序列采用所有方法共享的 12 个月块重采样，使用 4,000 次重采样估计主要比较区间，并以 24 个月块长作敏感性分析。重叠预测窗口不计为独立样本。多个提前期的次要检验采用 Holm 校正，主要比较与探索性分析分开。
-->

<span style="color: #c00000">合成实验先在每个数据种子内部平均初始化差，再对数据种子进行配对区间估计；对于多个机制分别报告结果。真实任务分别报告训练种子波动和时间区间不确定性，不能将它们合成虚增的样本数。</span>

<span style="color: #c00000">ETT / Weather 以预测起点为重采样单位，在每个起点保留完整的 $H$ 步预测及所有方法的配对结果。块长初值为 $\max(H,	ext{一周对应的步数})$，并以两倍块长作敏感性分析；最终规则在验证集上固定。气候案例采用 12 个月块长，以 24 个月作敏感性分析。各任务使用 4,000 次配对块重采样，区间只描述当前测试时段的不确定性，重叠窗口不当作独立样本。若有效块数太少，应报告区间不稳定，不能以增加重采样次数补足真实信息。次要预测长度与数据集比较采用 Holm 校正，主比较与探索性分析分开。</span>


<!-- Previous wording — preserved for review
将相对充分选参的普通 KD 在主要真实任务上降低至少 10% nRMSE，且配对区间排除零收益，作为“大幅提升”的项目目标。这个门槛不是已有结果或功效保证。即使达到门槛，也必须同时支持 SPT 相对随机树的作用，才能主张 SPT 的方法贡献；若只观察到普通分解监督有效，应据实收窄结论。
-->

<span style="color: #c00000">公开主终点固定为 ETTh1、MS、$L=96$、$H=96$、较小学生预算下的完整预测段 RMSE。相对充分选参且使用同一干预缓存的普通 KD，降低至少 10% RMSE，且 95% 配对区间排除零收益，作为“大幅提升”的预设项目目标。相同样本与标准化下，这相当于至少 19% MSE 降低；不能把 10% MSE 与 10% RMSE 混称。气候案例另沿用 10% nRMSE 目标，独立判断，不与公开任务合并为一个百分比。</span>

<span style="color: #c00000">该门槛是研究目标，不是已有结果或功效保证。只有 F11 相对 F10、F01 的关键比较也支持改善，才主张节点监督及 SPT 的独立贡献；关键确认性比较采用 Holm 校正控制多重性。ETTh2 和 Weather 用于检查可迁移性，结论按实际覆盖的任务范围表述。若只有合成通道有效，结论限于机制成立；若只优于小学生却未优于教师，结论是压缩或小模型效率改善；若要宣称超越教师，必须单独展示对冻结教师的直接比较及区间。</span>


先完成一个精确机制、两档样本量和两次初始化的冒烟验证，再展开登记的合成比较；该步骤只排查实现与预算，不挑选有利机制。长实验启动前，根据实测单次成本估算总预算。若精确通道上的闭合失败、Syn 显著违反非负性、归一化不稳定，立即停止。若精确通道通过但完整方法对普通 KD 与随机树均无稳定优势，暂停真实任务扩展，优先判断结构与监督假设是否失败。训练失败、无效树和额外查询均纳入成本及失败率报告。

# 附录 D 理论边界与文献依据

## D.1 本方案声称与不声称的内容

本方案提出一种将信息分解用于概率模块监督的构造。式（A7）、（A9）与（A13）分别建立期望对应、分布重构和条件近似上界；这些命题不建立预测提升定理。SPT 的节点是树路径相关的层级贡献，不能称为唯一的高阶 PID 原子。信息协同与函数中的乘法项也不一一对应。

PID 冗余蒸馏、交互专家网络和层级加性预测已有相关研究，因此创新候选定位限于“共同干预通道下的节点密度比监督与 SPT 组织的结合”。完整的创新性判断仍需要围绕这一具体构造继续查重。首轮选择强约束原型，目的在于识别有效机制，而非同时提出新的信息指标、密度估计器和大规模网络架构。

## D.2 当前手稿与软件依据

<!-- Previous wording — preserved for review
2026 年 11 月 14 日重新核对 Zotero。旧父条目 `P6UJCVG8` 已删除。当前可用新题名主文为 *Revealing hierarchies of synergistic causal interactions in complex systems*，父条目 `4A3Q7YYM`、附件 `VY7ZYPAM`；补充材料来自父条目 `R68U4QXB`、附件 `UTEBTIWV`。主文与补充材料分别于 2026 年 10 月 30 日、10 月 25 日导入，没有明确稿件版本日期，不能确认二者为同版的最新组合。
-->

<span style="color: #c00000">2026 年 11 月 15 日再次核对 Zotero。旧父条目 `P6UJCVG8` 已删除。当前可用新题名主文为 *Revealing hierarchies of synergistic causal interactions in complex systems*，父条目 `4A3Q7YYM`、附件 `VY7ZYPAM`；补充材料来自父条目 `R68U4QXB`、附件 `UTEBTIWV`。两份全文与上一轮核对一致，分别于 2026 年 10 月 30 日、10 月 25 日导入，但没有明确稿件版本日期，仍不能确认二者为同版的最新组合。</span>


理论依据为主文 Methods 式（4）—（12）以及补充材料 S1—S4；已有预测校准依据为主文 Fig. 3 和补充材料 S10.1.2。本文的式（A1）—（A13）是围绕这些定义展开的研究构造，不冒充原稿已经提出的训练方法。现有主文报告 Ξ-Shapley 校准相对冻结 UniCM 的平均 nRMSE 降低 10.65%；该结果使用独立于所选 SPT 的精确 Ξ-Shapley，不能据此宣称 SPT 学生已经得到验证。

EID 本地源码版本为 0.3.0；本设想不涉及该版本的远端发行状态。核对范围包括 `analysis.py` 的模型与样本入口、`estimators/neural.py` 的共享条件通道及边缘化、`spt.py` 的搜索与非负性约束，以及 `docs/method_contract.md` 和 `docs/source_manifest.json` 的抽取边界。0.3.0 新增 Queyranne 搜索是实现扩展；已读补充材料 S4 描述的主要大节点路径仍为谱候选，二者不可混称为同一版稿件算法。

## D.3 参考文献与阅读范围

[1] Ryan Y, Man I H, Kuek A, Liang P P, Lee R K W. *Self-Captioning Multimodal Interaction Tuning: Amplifying Exploitable Redundancies for Robust Vision Language Models*. ICML, 2026. Zotero `9S554YK7`，PDF `XNBY9PKR`。全文方法 §4、实验 §5 与限制；支持数据交互构造的动机，不提供普遍预测收益保证。[本地文库条目](https://www.zotero.org/users/15077912/items/9S554YK7)。

[2] Martínez-Sánchez Á, Lozano-Durán A. *Cause-and-effect approach to turbulence forecasting*. arXiv:2509.25065v1, 2025. Zotero `R8I9XICA`，PDF `S96WFTNA`。所读本地全文为 2025 年预印本，期刊元数据为 2026 年；依据 §2、§4、§5.1，区分观测 SURD 与模型干预 PEID。[原文](https://arxiv.org/abs/2509.25065v1)。

[3] Blümel M, Schneider A C, Neuhaus V, et al. *Redundancy maximization as a principle of associative memory learning in Hopfield networks*. Nature Communications, 2026, 17:11499. DOI: 10.1038/s41467-026-78777-2. Zotero `YTJBP7UH`，PDF `H27NLPDC`。全文 Results、Methods 和 Fig. 3—4；容量提升不等于一般预测模型的同幅度提升。[原文](https://doi.org/10.1038/s41467-026-78777-2)。

[4] Westphal C, Hailes S, Musolesi M. *Partial Information Decomposition for Data Interpretability and Feature Selection*. AISTATS, PMLR 258, 2025. Zotero `BGLF75AD`，PDF `6YGVZV4V`。全文 §5—§8；其逐特征量、算法假设与本设想的节点概率分解不同。[本地文库条目](https://www.zotero.org/users/15077912/items/BGLF75AD)。

[5] Yang M, Chang Z, Zhou C, et al. *Revealing hierarchies of synergistic causal interactions in complex systems*. 未注明版本日期的本地手稿。主文与补充材料定位、版本限制及所用章节见 D.2。[主文条目](https://www.zotero.org/users/15077912/items/4A3Q7YYM)。

[6] Dissanayake P, Hamman F, Halder B, et al. *Quantifying Knowledge Distillation using Partial Information Decomposition*. AISTATS, PMLR 258:4474–4482, 2025. 已核对出版方摘要与方法概述，作为近邻方法 RID 的定位依据；正式复现前须继续核对全文实现。[出版方页面](https://proceedings.mlr.press/v258/dissanayake25a.html)。

[7] Xin J, Yun S, Peng J, et al. *I²MoE: Interpretable Multimodal Interaction-aware Mixture-of-Experts*. ICML, 2025. 已核对原文 §3 的交互专家与训练目标；用于区分既有交互专家构造和本方案的共同通道密度比监督。[原文](https://arxiv.org/html/2505.19190v1)。

[8] Feddersen L, Cleophas C. *Hierarchical Neural Additive Models for Interpretable Demand Forecasts*. arXiv:2404.04070, 2024. 已核对作者摘要，用于确认人为指定交互层级的预测网络已有先例；未据此判断具体实现的优劣。[作者页面](https://arxiv.org/abs/2404.04070)。

<!-- Insertion — no previous wording -->

<span style="color: #c00000">[9] Liu Y, Hu T, Zhang H, et al. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR, 2024. 核对原文 §3、附录 A.1—A.2，以及作者数据加载和 MS 输出选取代码；作为教师架构、ETT / Weather 任务与划分依据。[原文](https://arxiv.org/html/2310.06625v4)、[作者代码](https://github.com/thuml/iTransformer)、[数据加载器](https://github.com/thuml/iTransformer/blob/main/data_provider/data_loader.py)。</span>

<span style="color: #c00000">[10] Zhou H, Zhang S, Peng J, et al. *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*. AAAI, 2021. 本次核对 ETT 作者数据仓库的字段与来源说明，未据此引入原文模型性能结论。[ETDataset](https://github.com/zhouhaoyi/ETDataset)。</span>

<span style="color: #c00000">[11] Nie Y, Nguyen N H, Sinthong P, Kalagnanam J. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*. ICLR, 2023. 核对作者仓库的通道独立设计、监督学习入口与数据下载入口；正式复现需固定版本和完整配置。[作者实现](https://github.com/yuqinie98/PatchTST)。</span>

<span style="color: #c00000">[12] Zeng A, Chen M, Zhang L, Xu Q. *Are Transformers Effective for Time Series Forecasting?* AAAI, 2023；Wang Y, Wu H, Dong J, et al. *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*. NeurIPS, 2024. 本次核对两者作者仓库的模型定位和复现入口，尚未运行复现。[DLinear](https://github.com/cure-lab/LTSF-Linear)、[TimeXer](https://github.com/thuml/TimeXer)。</span>

<span style="color: #c00000">[13] Max Planck Institute for Biogeochemistry. *Weather station data*. 本次核对数据站入口；本研究拟采用的 2020 年、21 变量、10 分钟版本还以 [9] 的基准说明和冻结的数据快照为准。[原始数据站](https://www.bgc-jena.mpg.de/wetter/)。</span>

<span style="color: #c00000">[14] Yuan Y, Ding J, Qiu Z, et al. *Learning the coupled dynamics of global climate modes*. Nature Machine Intelligence, 2026. DOI: 10.1038/s42256-026-01245-5. 核对作者代码仓库及 v1.0 发布记录；本次未从出版方页面取得全文，预训练细节依据 [5] 的 S10.1.2，未把公开代码误写为已确认公开权重。[作者仓库](https://github.com/tsinghua-fib-lab/UniCM-Global-Climate-Modes)、[发布记录](https://github.com/tsinghua-fib-lab/UniCM-Global-Climate-Modes/releases/tag/v1.0)。</span>


<!-- Insertion — no previous wording: first experiment diagnosis and revised protocol -->

# <span style="color: #c00000">附录 E 首轮复核与实验方案调整</span>

## <span style="color: #c00000">E.1 当前结果支持什么</span>

<span style="color: #c00000">本节依据已完成的 150 次拟合、实际训练脚本和保存的教师概率表。原始文件保留在 `experiments/spt_distillation/results/results.json`，SHA-256 为 `0d67bf0fb4fc8ec991fdee847d8edb7ead418a20a7b8d8281694909b1cba1f2b`。首轮使用四变量 `(X₁ XOR X₂) AND (X₃ XOR X₄)` 加 10% 翻转噪声，是独立实验方案对 C.2 八变量设计的先导收缩。当前先执行本节诊断，C.4—C.5 的真实任务扩展暂缓。</span>

| <span style="color: #c00000">配对比较</span> | <span style="color: #c00000">平均 KL 差，nats</span> | <span style="color: #c00000">95% 配对 t 区间</span> | <span style="color: #c00000">完整方法更低的数据集</span> |
|---|---:|---|---:|
| <span style="color: #c00000">完整 SPT − 同树无节点监督</span> | <span style="color: #c00000">−0.003170</span> | <span style="color: #c00000">[−0.006405, 0.000064]</span> | <span style="color: #c00000">9/10</span> |
| <span style="color: #c00000">完整 SPT − 普通 MLP 蒸馏</span> | <span style="color: #c00000">0.003995</span> | <span style="color: #c00000">[−0.000221, 0.008211]</span> | <span style="color: #c00000">2/10</span> |
| <span style="color: #c00000">完整 SPT − 交叉树 13∣24</span> | <span style="color: #c00000">0.004287</span> | <span style="color: #c00000">[−0.001038, 0.009612]</span> | <span style="color: #c00000">2/10</span> |
| <span style="color: #c00000">完整 SPT − 交叉树 14∣23</span> | <span style="color: #c00000">0.004096</span> | <span style="color: #c00000">[−0.002087, 0.010280]</span> | <span style="color: #c00000">3/10</span> |

<span style="color: #c00000">“同树内改善 10.4%”是局部方向性信号，尚不支持完整方法优于普通蒸馏或 SPT 分组具有优势。区间未校正多重性，不能改用其他事后检验宣称确认成功。这里的重复单位是固定机制下不同的带噪标签数据集，不是十个独立机制。</span>

<span style="color: #c00000">EID 返回预期根分裂 12∣34，根与两个子节点的 Syn 分别为 0.082283、0.101749、0.101749 nats。共同概率表的重构误差为机器精度量级。本次重新核算保存的三棵树，最小 Syn 为 $-5.55\times10^{-18}$ nats；原定容差 $10^{-10}$ nats 内的负值共 4 个，显著违反非负性的数量为 0。现有证据没有指向选树错误或 EI 估计噪声；本轮使用精确离散求和，未使用连续密度估计。</span>

## <span style="color: #c00000">E.2 已确认的目标错配：精确教师与有限带噪标签</span>

<span style="color: #c00000">首轮主要评价 $R=\mathbb E_q\mathrm{KL}(p_T\Vert p_{\boldsymbol\theta})$，训练却同时最小化经验标签负对数似然和精确教师 KL。教师已经是真实条件分布，有限标签不会补充未知机制，反而带来抽样波动。这种设置适合考察标签噪声下的正则化，却不利于单独检验能否准确迁移教师结构。</span>

<span style="color: #c00000">令 $n_{\mathbf{x},y}$ 为训练集中输入 $\mathbf{x}$、类别 $y$ 的次数，$n_{\mathbf{x}}=\sum_y n_{\mathbf{x},y}$，总标签数为 $N$。先忽略参数共享、权重衰减和节点损失。在每个状态自由选择预测概率时，训练目标等价于</span>

$$
\mathcal L(p)=
-\sum_{\mathbf{x},y}\left[
\frac{n_{\mathbf{x},y}}{N}+\lambda_{\mathrm{KD}}q(\mathbf{x})p_T(y\mid\mathbf{x})
\right]\log p(y\mid\mathbf{x})+\mathrm{const}. \tag{E1}
$$

<span style="color: #c00000">在各状态的概率单纯形上最小化，得到</span>

$$
p^*(y\mid\mathbf{x})=
\frac{n_{\mathbf{x},y}/N+\lambda_{\mathrm{KD}}q(\mathbf{x})p_T(y\mid\mathbf{x})}
{n_{\mathbf{x}}/N+\lambda_{\mathrm{KD}}q(\mathbf{x})}. \tag{E2}
$$

<span style="color: #c00000">本轮 $N=64$、$q=1/16$、$\lambda_{\mathrm{KD}}=1$，故 $p^*=(n_{\mathbf{x},y}+4p_T)/(n_{\mathbf{x}}+4)$。这相当于每种输入用 4 条教师软标签，与实际抽到的硬标签混合。对保存的十组标签逐一计算，式（E2）对应的平均教师 KL 为 **0.022227 nats**；普通 MLP 的最终值为 **0.023353 nats**。二者接近，但未保存最终逐状态预测，不能据此断定网络已达到该最优点。</span>

<span style="color: #c00000">这个 0.022227 不是不可突破的误差下界，也不能直接与网络误差相减作因果归因。它说明即使完全优化当前混合目标，也通常不会回到 $R=0$；理想教师本身的 $R$ 是零。删除硬标签项仅用于本轮已知真实教师的机制诊断。真实任务中教师可能偏误，仍需真实标签校正，不能把此结论推广为“蒸馏都应去掉标签”。Bayes 教师降低训练目标方差的研究提供相关背景，但式（E1）—（E2）及上述数值直接来自本实验。[15]</span>

## <span style="color: #c00000">E.3 已确认的结构事实：剩余信息少，不等于剩余函数容易学</span>

<span style="color: #c00000">当前 `TreeStudent` 是七个模块并行读取原始源，再相加输出分数。根模块直接读取四个原始变量，没有接收两对变量已经学到的表征。因此，SPT 的层级只决定模块读取哪些源，还没有成为复用中间计算的网络层级。</span>

<span style="color: #c00000">这个区别在本通道可以精确写出。定义 $z_i=(-1)^{x_i}$，$a=\ln3$，$c=\ln(9/7)$，以及节点的类别证据差</span>

$$
\delta_v(\mathbf{x}_{A_v})=r_v(\mathbf{x}_{A_v},1)-r_v(\mathbf{x}_{A_v},0). \tag{E3}
$$

<span style="color: #c00000">教师的对数几率为</span>

$$
\ell_T(\mathbf{x})
=\log\frac{p_T(1\mid\mathbf{x})}{p_T(0\mid\mathbf{x})}
=-a-az_1z_2-az_3z_4+az_1z_2z_3z_4. \tag{E4}
$$

<span style="color: #c00000">SPT 的三个内部节点满足</span>

$$
\delta_{12}=-c-az_1z_2,\qquad
\delta_{34}=-c-az_3z_4,\qquad
\delta_V=c+az_1z_2z_3z_4. \tag{E5}
$$

<span style="color: #c00000">式（E4）由 $P(Y=1\mid\mathbf{x})\in\{0.1,0.9\}$ 直接代入得到；式（E5）由四状态的子组边缘概率代入式（A6）得到，并已在全部 16 个输入上核对。两个局部节点吸收二阶项后，根节点的非恒定类别证据恰好只剩四阶奇偶项。**根节点 Syn 较小，只约束平均信息残余，没有保证其类别证据的函数阶数更低。**</span>

<span style="color: #c00000">两棵交叉树则有四个单源证据和两个子节点证据恒为零，根证据为 $r_V=\log(p_T/p_0)$。它们退化为“根部学习完整教师函数，其他模块接受零目标正则化”的对照；并没有因为分组不符合 SPT 就丧失预测表达能力。相应根类别证据同时包含二阶与四阶项。</span>

<span style="color: #c00000">这些是可精确验证的函数事实。四阶项在本网络和优化器下是否导致更慢学习，目前只是解释假设：现有结果未保存逐节点误差、逐状态最终预测或梯度，尚不能认定瓶颈已经定位到根节点。神经网络频谱偏置研究支持检查学习速度与函数频谱的关系，但连续 Fourier 频率结论不能直接当作本例 Boolean 奇偶项的优化定理。[16]</span>

<span style="color: #c00000">容量比较也需要更细。原模型四个单源头共 424 个参数，约占 782 个参数的 54.2%，其教师目标却全为零；直接读取全部源的根模块只有 130 个参数，普通 MLP 的 770 个参数则都用于完整输入预测。因此，参数总量接近不意味着有效容量分配相同。这个差异是待检验的结构因素，不能把它藏在“同容量”三个字后面，也不应在看到结果后只为 SPT 删除零模块而不给对照同样规则。</span>

## <span style="color: #c00000">E.4 可严格消除的冗余监督：只匹配类别间证据</span>

<span style="color: #c00000">给同一个输入的全部类别分数加上相同常数，不会改变 softmax。原始节点平方损失同时要求拟合类别间差异与类别共同偏移，后一部分对最终概率没有直接作用。</span>

<span style="color: #c00000">令 $\mathbf{r}_v\in\mathbb R^K$ 收集节点在全部类别上的证据，$\boldsymbol 1$ 为 $K$ 维全 1 向量，定义中心化矩阵及监督目标</span>

$$
\mathbf P=\mathbf I_K-\frac{1}{K}\boldsymbol 1\boldsymbol 1^{\mathsf T},\qquad
\widetilde{\mathbf r}_v=\mathbf P\mathbf r_v. \tag{E6}
$$

<span style="color: #c00000">单源向量 $\mathbf u_i$ 同样中心化。由于减去的均值对类别相同，</span>

$$
\operatorname{softmax}\!\left(\log\mathbf p_0+\sum_i\mathbf u_i+\sum_v\mathbf r_v\right)
=
\operatorname{softmax}\!\left(\log\mathbf p_0+\sum_i\mathbf P\mathbf u_i+\sum_v\mathbf P\mathbf r_v\right). \tag{E7}
$$

<span style="color: #c00000">其中 $\mathbf p_0$ 为类别基准概率向量，$\log$ 按元素作用。首轮三棵树在式（E7）下的概率重构最大误差为 $1.11\times10^{-16}$。对任意预测误差向量 $\mathbf e$，还有</span>

$$
\frac{1}{K}\lVert\mathbf e\rVert_2^2
=\frac{1}{K}\lVert\mathbf P\mathbf e\rVert_2^2+
\left(\frac{\boldsymbol 1^{\mathsf T}\mathbf e}{K}\right)^2. \tag{E8}
$$

<span style="color: #c00000">所以可把式（B2）中的误差改为中心化误差，保留原类别、叶节点与内部节点的平均权重。二分类时，每个模块对应 $(\widehat\delta_v-\delta_v)^2/4$，不能直接用未除以 4 的差分平方，再把系数仍称为完全相同。第一次消融保留原来的两个输出及全部参数，只改变损失投影，隔离监督的作用。</span>

<span style="color: #c00000">这一步改变训练目标，不修改 PEID、Syn 或标准 SPT。中心化证据的教师期望一般不再等于原节点 Syn，故 EI/SPT 和非负性诊断仍使用原始 $r_v$。原始证据和两类误差分别记录。准确概率重构得以保留，训练更快或预测更好仍是待检验假设。</span>

## <span style="color: #c00000">E.5 更值得加强的方向：让层级真正参与计算</span>

<span style="color: #c00000">下一候选方法是**SPT 引导的递归交互蒸馏**。保留原信息分解，由子组先形成可学习表征，再供父节点计算剩余交互：</span>

$$
\mathbf h_i=(x_i),\qquad
\mathbf h_A=\phi_A(\mathbf h_L,\mathbf h_R),\qquad
\widehat{\mathbf r}_A=\rho_A(\mathbf h_A). \tag{E9}
$$

<span style="color: #c00000">最终仍按式（A11）相加并归一化。这样，正确分组下的父节点有机会利用已经识别两组局部差异的表征，而不必从四个原始变量重新学习全部组合。是否确实形成这种表征，须用节点预测和干预消融验证，不能仅凭架构命名判断。</span>

<span style="color: #c00000">四变量原型采用可直接配对的具体实现：保留四个原单源头；每个内部节点用两层宽 8 的 MLP 输出二维 $\mathbf h_A$，再接一个二维到两类证据的线性头。并行对照使用同样的编码与读出，父节点仍读原始源；递归组仅把根输入改为两个子节点的二维表征。两组的根输入维数都为 4，各有 **800 个参数**，三种分组均使用相同模块形状和初始张量。普通 MLP 仍是 770 参数的外部参照；结构归因以精确匹配的 800 参数组之间比较为准。</span>

<span style="color: #c00000">子表征不强制等于子组的目标概率。否则交叉树子组概率为常数，会被人为压成无法预测的网络，比较不公平。二维表征也不是二比特瓶颈，连续实值向量仍可编码多种源状态。允许各组通过最终预测梯度学习保留所需信息，维数与约束必须相同。递归表征是否充分是新增近似条件，式（A9）的教师恒等式不能保证任意压缩后的学生仍可精确表示它。</span>

## <span style="color: #c00000">E.6 下一轮按三个问题推进</span>

<span style="color: #c00000">下表是待执行方案。本次只复核缓存和解析恒等式，未重新训练、未提交集群作业。原来的 150 次拟合与原始数值不覆盖。先做第 1 步，后两步根据预登记诊断决定是否继续；不一次启动所有组合。</span>

| <span style="color: #c00000">步骤</span> | <span style="color: #c00000">控制与唯一重点</span> | <span style="color: #c00000">配置与拟合数</span> | <span style="color: #c00000">应回答的问题</span> |
|---|---|---|---|
| <span style="color: #c00000">1：去除标签抽样干扰</span> | <span style="color: #c00000">原网络与原始节点损失不变，设硬标签系数为 0</span> | <span style="color: #c00000">普通 MLP ＋ 3 棵树 × 有/无节点监督，共 7 组；3 个初始化，21 次</span> | <span style="color: #c00000">没有混合目标偏移时，节点监督或分组是否仍影响学习</span> |
| <span style="color: #c00000">2：中心化监督</span> | <span style="color: #c00000">与步骤 1 的有节点监督组共享原结构、初始化、系数和预算</span> | <span style="color: #c00000">3 棵树各增加中心化损失版本，3 个初始化，新增 9 次</span> | <span style="color: #c00000">类别共同偏移的拟合是否造成额外优化负担</span> |
| <span style="color: #c00000">3：计算结构</span> | <span style="color: #c00000">新的 800 参数并行/递归网络精确配对</span> | <span style="color: #c00000">2 种计算结构 × 3 棵树 × 无节点/中心化节点监督 × 3 个初始化，36 次</span> | <span style="color: #c00000">子表征复用是否产生 SPT 特有的收益</span> |

<span style="color: #c00000">步骤 1—2 使用原初始化种子 100—102，方便配对诊断；精确教师与全部状态固定，因此不重复虚构十组“无标签数据种子”。这三次初始化只描述优化随机性。步骤 3 使用 200—202，所有组共享初始化张量；新种子仍不等于独立新机制，三个阶段均属于探索性机制诊断。</span>

<span style="color: #c00000">全组固定 AdamW、原学习率与权重衰减、全 16 状态、$\lambda_{\mathrm{KD}}=1$、有节点组 $\lambda_{\mathrm{node}}=0.1$。统一训练到 5,000 步，同时报告预登记的 1,000 步与 5,000 步结果，后者为本轮主终点。若仍未稳定，标为“未收敛”，另开一次共同预算的延长验证，不选某个 SPT 恰好领先的中间步骤。原结果中 C 在 800 步暂优于交叉树，到 1,000 步排序反转，正说明单个截点不足以建立稳定优势。</span>

<span style="color: #c00000">以原实验约 1.7—1.9 秒/千步/次的已测开销粗估，第 1 步约需 3—4 CPU 分钟，全部条件顺利推进约需 10—15 CPU 分钟，另外计入进程、记录和排队开销。这是同环境的数量级估计，不是性能承诺。先测单次成本再决定实际运行配置；本节不启动长期调参或真实数据大实验。</span>

<span style="color: #c00000">每 100 步记录 $R$、完整训练目标、KD 与节点损失，以及每个节点的类别差分误差、共同偏移误差和梯度范数。固定若干记录点计算 KD 梯度与节点梯度的夹角，并记录零梯度情况；不据此动态改权重。保存 1,000 与 5,000 步的 16×2 最终概率和 7×16×2 模块输出，足以区分根部学习不足、误差抵消与辅助损失冲突，不必持久化大量模型权重。</span>

<span style="color: #c00000">预先报告：同树有无监督的差；SPT 与两种交叉树的差；递归与并行结构的差；以及“递归相对并行的改善在 SPT 上是否更大”的交互对比。三种树均分别列出，不能只挑较弱的交叉树。零节点是否占用无效容量作为随后独立消融，规则同时适用于全部树；不与结构和监督改动合并实施。</span>

<a id="e7-practical-acceptance"></a>

## <span style="color: #c00000">E.7 继续、收窄或停止的标准</span>

<!-- Insertion — practical acceptance criteria added after the initial results, 2026-11-15 -->

<span style="color: #c00000">**主验收指标与展示精度。** 当前四变量诊断仅以 5,000 步的平均教师 KL $R$ 为主验收指标，单位为 nats，越低越好；先计算每个初始化的精确状态平均，再对三个初始化等权平均。主报告保留三位小数，低于 0.001 的数显示为“&lt;0.001”。1,000 步结果和其他指标仅作辅助诊断，不以它们替换主终点寻找阳性结论。</span>

<span style="color: #c00000">**实际变化门槛。** 对每个预先指定的对照，只有平均 $R$ 的绝对变化至少为 0.01 nats，且相对对照的变化至少为 10%，才报告“明显改善”或“明显变差”；其余统一报告“基本不变”。等价地，使用阈值 $\max(0.01\,\mathrm{nats},\,0.10R_{\mathrm{baseline}})$，下降为改善、上升为变差。以未四舍五入的数值判定；对照为零时仍用 0.01 nats 的绝对门槛，不计算相对百分比。这是当前实验的实际收益标准，不是统计等效性或显著性检验，也不改变 Syn 数值容差。</span>

<span style="color: #c00000">**通过与报告。** 达到幅度门槛后，三个配对初始化的变化方向还须一致；若反转，报告“方向不稳定，暂不通过”。完整方法须分别超过普通蒸馏与两棵交叉树的门槛，才称为取得预测优势。同树监督、中心化与递归消融各按其预定对照验收。未达到门槛的比较只列主指标及“基本不变”，不展开微小差值、百分比或优劣排序。高精度原值仍保留供复核，梯度与节点误差仅在解释数值失败或达到门槛的变化时展开。</span>

<span style="color: #c00000">**适用范围。** 上述门槛是看到首轮结果后，按用户对实际收益的要求为下一轮制定的标准，不追称为首轮预登记条件。用它重述首轮四项比较，均应报告“基本不变”；E.1 的历史数值保留为原始记录。下文所说的“收益”“优势”和“有效”均须满足本节门槛；若只剩微小变化，则不作为推进真实数据大实验的依据。其他通道或真实数据任务须在执行前按其主指标和单位另定实际门槛，不能照搬 0.01 nats。</span>

<span style="color: #c00000">若去掉带噪标签后，各组都快速达到近零 KL，说明原实验主要受目标错配或任务过易影响；下一阶段应重新定义可识别的容量与计算预算，而非继续宣称此例有预测精度优势。若中心化对所有树均有效而 SPT 没有额外收益，应将贡献收窄为证据监督方式。若只有递归网络中的 SPT 有优势，则支持“结构与计算方式的匹配”这一条件性假设，不能回写为原始并行模型已经成功。</span>

<span style="color: #c00000">只有明确的机制诊断得到支持后，才登记跨机制、容量和独立种子的验证，并恢复 C.4 的公开基准。后续机制需包含单源通道、当前分层通道与纯四阶奇偶通道，按全部结果报告。纯四阶奇偶的最优分裂可能并列，须记录并列情况，不强求唯一正确树；它可检验 SPT 优势是否依赖可复用的局部信息。</span>

<span style="color: #c00000">未查询组合上的泛化仍未检验。若后续限制学生可见输入，必须另划留出组合，并计算构树、子集边缘化和节点信号所需的全部教师查询；不能用包含留出组合的完整概率表免费生成监督，再声称教师查询样本效率提升。真实教师可能错误的实验另保留真实标签，对教师与学生同时评价；已知概率教师的本轮实验只能检验学习或计算效率，不能超过其 Bayes 最优预测。</span>

<span style="color: #c00000">若公平匹配的递归网络和中心化监督仍不支持 SPT 优于交叉树及普通蒸馏，保留负结果，停止当前“信息最优树自动带来预测优势”的路线。可再研究信息结构与函数可学习性之间需要什么附加条件，但不通过反复改变机制、损失和停止步数来寻找优势。</span>

## <span style="color: #c00000">E.8 依据与复核范围</span>

<span style="color: #c00000">2026 年 11 月 15 日再次通过 Zotero 检查 `4A3Q7YYM / VY7ZYPAM` 与 `R68U4QXB / UTEBTIWV`，重读主文 Methods 式（9）—（12）与补充材料 S4.1—S4.2。两份索引全文与本次前一轮核对一致，主文与补充材料的同版关系仍未确认。标准 SPT 优化原始信息残余，本节没有更改其目标或非负性定义。新增式（E1）—（E9）为本次针对蒸馏原型的推导，不冒充原稿已有理论。</span>

<span style="color: #c00000">可运行 `experiments/spt_distillation/diagnose.py` 复核配对差、混合目标解析解、全部 16 状态的节点证据展开及中心化重构。该脚本只读原始结果，不训练模型、不新增教师查询。未保存的逐节点学生行为和梯度无法由缓存恢复，因此关于优化瓶颈的解释保留为假设。</span>

<span style="color: #c00000">[15] Menon A K, Rawat A S, Reddi S, et al. *A statistical perspective on distillation*. ICML, PMLR 139:7632–7642, 2021. 本次核对出版方摘要中 Bayes 教师与方差降低的论述，作为背景；本节解析解独立推导。[出版方页面](https://proceedings.mlr.press/v139/menon21a.html)。</span>

<span style="color: #c00000">[16] Rahaman N, Baratin A, Arpit D, et al. *On the Spectral Bias of Neural Networks*. ICML, PMLR 97:5301–5310, 2019. 本次核对出版方摘要的频率依赖学习速度，不将其视为本实验 Boolean 频谱结论的直接证明。[出版方页面](https://proceedings.mlr.press/v97/rahaman19a.html)。</span>
