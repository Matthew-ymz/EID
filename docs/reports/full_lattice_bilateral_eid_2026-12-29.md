# 全组合双侧有效信息分解：从 SPT/RPT 到布尔格元分解

现有的多叉（Multiway）协同划分树（SPT）与冗余划分树（RPT，下文均默认指多叉树）能够在多项式时间内将联合有效信息拆成全非负的源侧与目标侧层次结构，并在二者的乘积网格上构造双侧分解表。但任何树拓扑在数学上只能容纳互不相交或严格嵌套的子集族，无法同时保留交叉重叠的变量组合：以三变量动力系统为例，一棵源树或目标树最多只包含五个节点（多叉合并后可能缩至四个），必然遗漏部分两两组合。本文旨在基于当前的 SPT 与 RPT 框架，建立一套**真正遍历源变量与目标变量全部非空组合**（三变量下行列均完整覆盖 `1, 2, 3, 12, 13, 23, 123`）的双侧有效信息分解理论，直接回答四个核心问题：

1. **构造与唯一性**：如何从现有条件有效信息出发，把双侧分解从树网格无损拓展到全体非空子集的乘积布尔格，并赋予每个原子明确、可检验的物理含义？
2. **基本性质的相容边界**：兼容性、层次可加性、置换不变性与非负性这几条信息分解基本公理，究竟哪些可以同时严格成立，哪些存在不可逾越的数学冲突？
3. **与 SPT/RPT 的精确关系**：全组合分解表与现有的 SPT、RPT 以及 Shapley 归因之间，是否存在无损的微宏观映射，而非彼此割裂的两套算法？
4. **连续动力学与高维落地**：在连续三变量线性高斯动力系统以及高维复杂网络中，如何把全组合双侧表与 SPT/RPT 结合使用？

## 核心结论速览

在独立源干预与全源给定下目标条件独立这两条标准前提下，基于条件有效信息构造的**全组合双侧莫比乌斯分解**，是唯一能同时遍历源侧与目标侧全部非空组合、并精确还原任意源子集到任意目标子集有效信息的双侧框架。它的每一个单元格都有直接的物理对应：任意多体异或门向任意目标子集的广播，在全表中都表现为该行列交点处的唯一正尖峰；在独立擦除广播模型中，每个目标组合的格值精确等于恰好由该目标子集成功收到源信息的概率；当多条彼此重叠的并行机制共存时，全表无需取舍，零串扰、全非负地还原所有重叠组合。

更为关键的是，全组合分解表与现有的协同划分树、冗余划分树并非竞争方案，而是严格的微宏观嵌套关系。任意一棵源树与目标树都会通过最近公共祖先规则，把全部源组合与全部目标组合无重无漏地划分成若干互不相交的块；将全组合表按这些块直接相加，不仅精确还原对应的双侧树表，其行和与列和也必然回到严格非负的源树与目标树，同时按子集规模等额分摊即可直接给出主文定义的 Shapley 归因。

关于信息分解最受关注的非负性，本文给出了严格的不可能定理与边界刻画：在全组合表上，强兼容性、因果支撑忠实性与全格非负性在数学上不可兼得。负原子并非估计噪声，而是两类清晰物理过程的必然记账信号——一是多个重叠的低阶组合共用同一份信息，高阶项需要扣减这部分重复计数；二是原本只能在单路输出中以多源协同形式存在的信息，在结合另一路输出一起观测后，高阶协同消失并等量转化为单源可直接读出的信息。源树与目标树恰好在单侧自动吸收了第一类重复计数扣减，因此将两套工具组合为双尺度协议最为合理：小规模系统直接展示全组合表并叠印树块边界，大规模系统先用源树与目标树发现宏观模块，再在模块级布尔格上计算精确的全组合双侧表。这一框架的有效边界同样清晰：单侧树的非负闭合依赖源独立与给定全源下的目标条件独立，一旦存在未观测共享输出噪声或多步隐状态耦合，目标侧便会出现真实目标协同，届时必须保留完整残差项并单独诊断，不能对负值作任何静默截断。

## 目录

- [1 极简物理直觉：全组合原子的真实含义](#1-极简物理直觉全组合原子的真实含义)
  - [1.1 独立擦除广播：每一列都是精确的接收事件概率](#11-独立擦除广播每一列都是精确的接收事件概率)
  - [1.2 49 元正交物理基与重叠并行机制](#12-49-元正交物理基与重叠并行机制)
- [2 全组合双侧分解的严格定义与核心性质](#2-全组合双侧分解的严格定义与核心性质)
  - [2.1 从条件有效信息到双侧布尔格莫比乌斯表](#21-从条件有效信息到双侧布尔格莫比乌斯表)
  - [2.2 强兼容性、唯一性与条件共信息闭式](#22-强兼容性唯一性与条件共信息闭式)
  - [2.3 层次可加性：与 SPT/RPT 及 Shapley 归因的精确桥接](#23-层次可加性与-sptrpt-及-shapley-归因的精确桥接)
  - [2.4 全格熵共轭对偶与非负性成立的充分域](#24-全格熵共轭对偶与非负性成立的充分域)
- [3 非负性的理论边界：不可能定理与负原子的两类物理机制](#3-非负性的理论边界不可能定理与负原子的两类物理机制)
  - [3.1 两层非负性不可能定理](#31-两层非负性不可能定理)
  - [3.2 负原子的两类物理机制：低阶重复计数扣减与联合观测将协同转为单源](#32-负原子的两类物理机制低阶重复计数扣减与联合观测将协同转为单源)
  - [3.3 五类双侧分解方案在基本公理上的帕累托对照](#33-五类双侧分解方案在基本公理上的帕累托对照)
- [4 连续三变量动力系统与高维双尺度协议](#4-连续三变量动力系统与高维双尺度协议)
  - [4.1 连续三变量线性高斯系统：对称扩散、有向环流与有向链](#41-连续三变量线性高斯系统对称扩散有向环流与有向链)
  - [4.2 高维系统上的双尺度协同协议与适用边界](#42-高维系统上的双尺度协同协议与适用边界)
- [参考文献](#参考文献)
- [附录 A：核心定理的完整推导](#附录-a核心定理的完整推导)
- [附录 B：数值核验、算例详表与方法一致性记录](#附录-b数值核验算例详表与方法一致性记录)

## 术语与符号

| 术语 | 记号与含义 |
| :--- | :--- |
| 源、目标及全组合格 | 源变量索引集 $N=\{1,\dots,n\}$，目标索引集 $M=\{1,\dots,m\}$；全体非空子集构成的布尔格记为 $\mathcal{P}_+(N)=2^N\setminus\{\varnothing\}$ 与 $\mathcal{P}_+(M)=2^M\setminus\{\varnothing\}$。三变量下二者均为 $\{1,2,3,12,13,23,123\}$。补集统一简写为 $\bar J := M\setminus J$（单元素写 $\bar j := M\setminus\{j\}$）。 |
| 两条结构前提（A1、A2） | 共同因子化干预分布 $q(\boldsymbol{x},\boldsymbol{y})=q(\boldsymbol{x})p(\boldsymbol{y}\mid\boldsymbol{x})$ 下：**A1** 表示源变量相互独立（$\mathrm{TC}(\boldsymbol{x})=0$）；**A2** 表示给定全源后目标相互条件独立（$\mathrm{TC}(\boldsymbol{y}\mid\boldsymbol{x})=0$）。 |
| 有效信息与条件有效信息 | $\mathrm{EI}(A\to J) := I_q(\boldsymbol{x}_A;\boldsymbol{y}_J)$；条件有效信息 $\mathrm{EI}(A\to J\mid\bar J) := I_q(\boldsymbol{x}_A;\boldsymbol{y}_J\mid\boldsymbol{y}_{\bar J}) = \mathrm{EI}(A\to M)-\mathrm{EI}(A\to\bar J)$，单位为 $\mathrm{bit}$（$\log_2$）。固定 $J=M$ 得源侧预算 $\mathrm{EI}(A\to M)$，固定 $A=N$ 得目标侧净预算 $\mathrm{EI}(N\to J\mid\bar J)$。 |
| 划分树与组内/组间量 | 源侧 SPT $T_X$ 记录组协同 $\Xi(A)$ 与 $k$ 叉组间协同 $\xi(\mathcal{P})$（A1 下为条件总相关 $\mathrm{TC}\ge 0$）；目标侧 RPT $T_Y$ 记录组净冗余 $\Psi_M(J)$ 与 $k$ 叉组间净冗余 $\psi_M(\mathcal{P})$（A2 下为条件对偶总相关 $\mathrm{DTC}\ge 0$）。二者的乘积树表记为 $\Pi_{T_X,T_Y}(\alpha,\beta)$。 |
| 全组合双侧原子与边缘 | 定义在 $\mathcal{P}_+(N)\times\mathcal{P}_+(M)$ 上的全组合双侧元表记为 $\Lambda(A,J)$；其单侧行和与列和分别记为 $\Lambda_X(A):=\sum_{J\in\mathcal{P}_+(M)}\Lambda(A,J)$ 与 $\Lambda_Y(J):=\sum_{A\in\mathcal{P}_+(N)}\Lambda(A,J)$。 |
| LCA 专属子集纤维 | 给定树 $T_X$ 的节点 $\alpha\in V(T_X)$，其专属子集纤维 $\mathcal{U}_{T_X}(\alpha):=\{S\in\mathcal{P}_+(N): S\subseteq\alpha\text{ 且 }\forall c\in\mathrm{ch}_{T_X}(\alpha),\,S\not\subseteq c\}$，即以 $\alpha$ 为最近公共祖先的全部源子集。目标树 $T_Y$ 的纤维 $\mathcal{U}_{T_Y}(\beta)$ 对称定义。 |
| 条件共信息 | 采用 Bell–McGill 符号约定：$\operatorname{CoI}_k(Z_1,\dots,Z_k\mid C):=\sum_{\varnothing\neq U\subseteq\{1,\dots,k\}}(-1)^{|U|-1}H(Z_U\mid C)$，其中 $k=2$ 为条件互信息 $I(Z_1;Z_2\mid C)$。 |

---

## 1 极简物理直觉：全组合原子的真实含义

在展开一般代数定理之前，先通过两个最直观的三变量物理模型看清全组合矩阵 $\Lambda(A,J)$ 的每个格子到底在测什么，以及为什么单靠一棵 SPT 或 RPT 不足以替代全组合分解。

### 1.1 独立擦除广播：每一列都是精确的接收事件概率

考虑三个独立公平比特源 $\boldsymbol{x}=(X_1,X_2,X_3)$。由 $\{X_1,X_2\}$ 经异或门生成一个纯二体协同比特 $W=X_1\oplus X_2$，再通过三条彼此独立的二元擦除信道（BEC）分别送往三个目标 $Y_1,Y_2,Y_3$：每个目标 $Y_j$ 以概率 $1-\epsilon$ 完好收到 $W$，以概率 $\epsilon$ 收到擦除符号（丢失信息）。该系统同时满足 A1 与 A2。

直接计算所有目标子集 $J\subseteq\{1,2,3\}$ 上的条件有效信息 $\mathrm{EI}(S\to J\mid\bar J)$：只有当 $S$ 同时包含 $X_1,X_2$ 时才能确定 $W$；而目标块 $J$ 相对于组外目标 $\bar J$ 能带来新信息，当且仅当 $\bar J$ 中的所有目标全部被擦除（概率 $\epsilon^{|\bar J|}$），且 $J$ 中至少有一个目标成功收到 $W$（概率 $1-\epsilon^{|J|}$）。因此

$$
\mathrm{EI}(S\to J\mid\bar J)
=\mathbf{1}\bigl[\{1,2\}\subseteq S\bigr]\cdot \epsilon^{|\bar J|}\bigl(1-\epsilon^{|J|}\bigr).
$$

对源侧与目标侧同时做布尔格莫比乌斯反演（精确定义见第 2.1 节），非零项全部集中在源行 $A=\{1,2\}$，且对七个目标组合 $J\in\{1,2,3,12,13,23,123\}$ 给出极其透明的闭式：

$$
\Lambda\bigl(\{1,2\},\,J\bigr)
=(1-\epsilon)^{|J|}\,\epsilon^{3-|J|}
=\Pr\!\bigl(\text{恰好目标子集 } J \text{ 收到 } W\text{，其余目标全部擦除}\bigr)\;\ge\;0.
\tag{1}
$$

**这一公式直接揭示了全组合双侧原子的本原物理意义**：原子 $\Lambda(A,J)$ 度量的正是**由源组合 $A$ 协同生成、并恰好落入目标组合 $J$ 共同承载（且不被 $J$ 之外任何目标共享）的那份因果信息**。如图 1a 所示，在全量程 $\epsilon\in[0,1]$ 上，随着擦除概率增大，三路全冗余 $\Lambda(12,123)=(1-\epsilon)^3$ 单调快速衰减；两两冗余 $\Lambda(12,jk)=(1-\epsilon)^2\epsilon$ 先升后降并在 $\epsilon=1/3$ 处达峰（恰好丢掉一路、余下两路互备）；单目标独享 $\Lambda(12,j)=(1-\epsilon)\epsilon^2$ 在更强噪声 $\epsilon=2/3$ 处达峰（两路擦除、仅余一路独存）。七条曲线逐点之和严格等于总有效信息 $1-\epsilon^3$，且全程非负；同样地，若把擦除信道换成独立二元对称翻转信道 $\mathrm{BSC}(p)$，七列原子也全部保持严格非负，呈现出完全一致的“三路冗余 $\to$ 两两冗余 $\to$ 单路独享”物理重分布。

![图 1 独立擦除广播的七列演化与重叠并行机制的 7x7 全组合分解](assets/full_lattice_bilateral_20261229/fig1_toy_erasure_and_overlap.png)

**图 1　全组合原子的直观物理含义与重叠机制分辨。**　**a**　二体异或比特 $W=X_1\oplus X_2$ 经三条独立擦除信道发往 $Y_1,Y_2,Y_3$ 时，行 $A=\{1,2\}$ 下各阶目标原子与总有效信息随擦除率 $\epsilon\in[0,1]$ 的精确演化；实心圆点与竖直点线标出两两冗余峰值（$\epsilon=1/3$）与单目标独享峰值（$\epsilon=2/3$）。　**b**　四条独立并行通道 $(1\to 1)+(12\to 12)+(23\to 23)+(123\to 13)$ 叠加后的 $7\times 7$ 全组合双侧表 $\Lambda$（单位：bit），右栏与底栏分别为行和 $\Lambda_X$ 与列和 $\Lambda_Y$；青绿色虚线框标出共享节点 $2$ 的两条交叉重叠机制 $(12,12)$ 与 $(23,23)$。

### 1.2 49 元正交物理基与重叠并行机制

将式（1）推到无噪极限（$\epsilon=0$）并把源组推广到任意非空子集 $A\in\mathcal{P}_+(N)$、目标组推广到任意非空子集 $J\in\mathcal{P}_+(M)$：构造最简元电路——对源组 $A$ 取广义异或 $W_A=\bigoplus_{i\in A}X_i$，并仅向目标组 $J$ 无噪广播（$j\in J$ 时 $Y_j=W_A$，$j\notin J$ 时 $Y_j\equiv 0$）。那么在全部 $(2^n-1)(2^m-1)$ 个组合上（三变量下为 $7\times 7=49$ 个），有

$$
\mathrm{EI}(S\to T\mid\bar T)=\mathbf{1}[A\subseteq S]\cdot\mathbf{1}[J\subseteq T]
\quad\Longrightarrow\quad
\Lambda(S,T)=\delta_{S,A}\,\delta_{T,J}.
\tag{2}
$$

也就是说，**7×7 表中的全部 49 个原子每一个都对应一个真实、独立的元物理机制**，并在表上形成标准正交的独热尖峰（该格为 $+1\ \mathrm{bit}$，其余 $48$ 格严格为 $0$）。

进一步地，当多个独立并行子通道作用在变量的不同独立自由度（子比特或正交子空间）上时，联合有效信息严格可加，从而 $\Lambda$ 对并行机制严格线性可加。图 1b 展示了四条同时共存的并行机制：单源直连 $(1\to 1)$、两两重叠通道 $(12\to 12)$ 与 $(23\to 23)$、以及三体到双目标跨区广播 $(123\to 13)$。图中**两个青绿色虚线框**标出的 $(12,12)$ 与 $(23,23)$ 在源侧共享 $X_2$、在目标侧共享 $Y_2$，属于典型的**交叉重叠结构**。任何一棵单源树或单目标树（无论二叉还是多叉）都受限于层叠性，无法同时包含 `12` 与 `23` 两个交叉节点：若把它们合并为三叉根，就丢掉了两两结构；若强行选一个二分，则另一对被强行打散进根部。而全组合矩阵 $\Lambda$ 不仅完整保留全部七行七列，而且以精确的四个 $+1\ \mathrm{bit}$ 尖峰实现**全表非负、零串扰**的重构。

[返回目录](#目录)

---

## 2 全组合双侧分解的严格定义与核心性质

### 2.1 从条件有效信息到双侧布尔格莫比乌斯表

回顾 SPT 与 RPT 的共同起点 [1, 2]：在固定共同干预分布与预测步长下，源侧 SPT 分解的是固定全目标的预算 $\mathrm{EI}(A\to M)$，目标侧 RPT 分解的是固定全源的净预算 $\mathrm{EI}(N\to J\mid\bar J)=\mathrm{EI}(N\to M)-\mathrm{EI}(N\to\bar J)$。把两侧同时放开为任意非空子集 $(A,J)\in\mathcal{P}_+(N)\times\mathcal{P}_+(M)$，二者便统一于同一个双侧条件有效信息函数 $\mathrm{EI}(A\to J\mid\bar J)$：其最右列（$J=M$）恰为源侧预算 $\mathrm{EI}(A\to M)$，其最底行（$A=N$）恰为目标侧净预算 $\mathrm{EI}(N\to J\mid\bar J)$。

在乘积布尔偏序格 $(\mathcal{P}_+(N),\subseteq)\times(\mathcal{P}_+(M),\subseteq)$ 上，用双向容斥（即乘积布尔格的莫比乌斯反演）替换原先局限于单棵树节点集的树差分，定义**全组合双侧有效信息分解表** $\Lambda\in\mathbb{R}^{(2^n-1)\times(2^m-1)}$：

$$
\Lambda(A,J)
:=\sum_{\varnothing\neq S\subseteq A}\sum_{\varnothing\neq T\subseteq J}
(-1)^{(|A|-|S|)+(|J|-|T|)}\,\mathrm{EI}(S\to T\mid\bar T).
\tag{3}
$$

直观地，式（3）把 $\mathrm{EI}(A\to J\mid\bar J)$ 中已经由更小源子集 $S\subsetneq A$ 或更小目标子集 $T\subsetneq J$ 解释过的净信息逐层扣除，只留下在 $(A,J)$ 这一精确尺度上净新增的双侧交互。在合作博弈论语境下，式（3）正是双侧累积函数 $\mathrm{EI}(\cdot\to\cdot\mid\overline{\,\cdot\,})$ 的**双侧 Harsanyi 股息（bilateral Harsanyi dividend）** [6]。

单侧边缘同样具有对称的一维莫比乌斯形式：

$$
\Lambda_X(A)=\sum_{\varnothing\neq S\subseteq A}(-1)^{|A|-|S|}\,\mathrm{EI}(S\to M),
\qquad
\Lambda_Y(J)=\sum_{\varnothing\neq T\subseteq J}(-1)^{|J|-|T|}\,\mathrm{EI}(N\to T\mid\bar T).
\tag{4}
$$

### 2.2 强兼容性、唯一性与条件共信息闭式

式（3）并非众多人为备选之一，它由两条最基本的信息论要求唯一锁定，并且无需先验假设 A1 或 A2 即拥有极其简洁的香农熵闭式（完整证明见[附录 A](#附录-a核心定理的完整推导)）。

**定理 1（普适条件共信息闭式）。** 对**任意**联合分布 $q(\boldsymbol{x},\boldsymbol{y})$（无需假设 A1 或 A2）及任意 $(A,J)\in\mathcal{P}_+(N)\times\mathcal{P}_+(M)$，均有

$$
\Lambda(A,J)
=(-1)^{|A|-1}\,
\operatorname{CoI}_{|A|+|J|}\!\Bigl((X_i)_{i\in A},\,(Y_j)_{j\in J}\;\Big|\;\boldsymbol{y}_{\bar J}\Bigr).
\tag{5}
$$

式（5）中的符号因子 $(-1)^{|A|-1}$ 有明确的物理来源：源侧与目标侧在有效信息中扮演对偶角色——增加一个源变量时，正的“纯协同”对应负号翻正（例如二源一目标时 $-\operatorname{CoI}_3(X_1,X_2,Y)=I(X_1;X_2\mid Y)-I(X_1;X_2)$ 为正协同）；而增加一个目标变量时，正的“纯广播冗余”本身就带正号（例如一源二目标时 $+\operatorname{CoI}_3(X,Y_1,Y_2)=I(Y_1;Y_2)-I(Y_1;Y_2\mid X)$ 为正冗余）。因此源变量数 $|A|$ 每增一阶翻转一次符号，而目标变量数 $|J|$ 不翻转符号，恰好保证式（2）中全部 $(2^n-1)(2^m-1)$ 个元电路的原子全部为 $+1$。

**定理 2（全子系统强兼容性与唯一性）。** $\Lambda$ 是定义在 $\mathcal{P}_+(N)\times\mathcal{P}_+(M)$ 上**唯一**同时满足全部子系统兼容条件的矩阵：对任意非空子集 $A\subseteq N$ 与任意 $J,K\subseteq M$，

$$
\sum_{\varnothing\neq S\subseteq A}\sum_{\varnothing\neq T\subseteq J}\Lambda(S,T)
=\mathrm{EI}(A\to J\mid\bar J),
\qquad
\sum_{\varnothing\neq S\subseteq A}\sum_{\substack{T\in\mathcal{P}_+(M)\\ T\cap K\neq\varnothing}}\Lambda(S,T)
=\mathrm{EI}(A\to K).
\tag{6}
$$

式（6）的第二条等式尤为实用：原先的树双侧表 $\Pi_{T_X,T_Y}$ 只能还原树上已出现节点的裁剪子系统，而全组合表 $\Lambda$ 一次储存了**全部 $(2^n-1)(2^m-1)$ 个无条件子系统有效信息 $\mathrm{EI}(A\to K)$**。要读取任意源组 $A$ 传往任意目标组 $K$ 的有效信息，只需将所有源含于 $A$、且目标至少触及 $K$ 的原子直接相加即可；取 $A=N,K=M$ 即得总量严格闭合 $\sum_{A,J}\Lambda(A,J)=\mathrm{EI}(N\to M)$。

### 2.3 层次可加性：与 SPT/RPT 及 Shapley 归因的精确桥接

既然 $\Lambda$ 遍历了全部子集，它与现有的 SPT 和 RPT 之间是什么关系？核心桥梁在于每棵树诱导的**最近公共祖先（LCA）专属子集纤维**。

任取一棵合法的 SPT $T_X$（任意分支数 $k\ge 2$）。对于任意非空源子集 $S\in\mathcal{P}_+(N)$，由于 $T_X$ 的同层子块两两互不相交，树中存在**唯一一个最小的节点** $\alpha\in V(T_X)$ 包含 $S$（即 $S$ 在 $T_X$ 中的最近公共祖先）。将该节点的全部专属子集记为 $\mathcal{U}_{T_X}(\alpha)$。以三变量树 `((1,2), 3)` 为例：叶节点 `1, 2, 3` 和二元节点 `12` 的纤维各只含自身，而根节点 `123` 的纤维是 $\mathcal{U}_{T_X}(\{123\})=\{13,23,123\}$；若是三叉树 `(1, 2, 3)`，则根节点的纤维扩大为 $\{12,13,23,123\}$。显然，全体节点纤维构成整个布尔格的**严格不交划分**：

$$
\mathcal{P}_+(N)=\bigsqcup_{\alpha\in V(T_X)}\mathcal{U}_{T_X}(\alpha),
\qquad
\mathcal{P}_+(M)=\bigsqcup_{\beta\in V(T_Y)}\mathcal{U}_{T_Y}(\beta).
\tag{7}
$$

**定理 3（划分树层次可加聚合与 Shapley 归因还原）。**
1. **任意划分树无损粗粒化**：对**任意** SPT $T_X$ 与 RPT $T_Y$，按式（7）的纤维矩形块对 $\Lambda$ 求和，精确还原双侧树表 $\Pi_{T_X,T_Y}$；单侧聚合则分别精确还原严格非负的 SPT 与 RPT 节点值：
   $$
   \begin{aligned}
   \sum_{S\in\mathcal{U}_{T_X}(\alpha)}\sum_{T\in\mathcal{U}_{T_Y}(\beta)}\Lambda(S,T)
   &=\Pi_{T_X,T_Y}(\alpha,\beta),\\[3pt]
   \sum_{S\in\mathcal{U}_{T_X}(\alpha)}\Lambda_X(S)&=\xi_{T_X}(\alpha)\ge 0\quad(\text{A1}),\qquad
   \sum_{T\in\mathcal{U}_{T_Y}(\beta)}\Lambda_Y(T)=\psi_{T_Y}(\beta)\ge 0\quad(\text{A2}).
   \end{aligned}
   \tag{8}
   $$
   （叶节点处 $\xi_{T_X}(\{i\})=\mathrm{EI}(i\to M)$，$\psi_{T_Y}(\{j\})=\mathrm{EI}(N\to j\mid\bar j)$。）
2. **精确还原双侧 Shapley 归因**：按子集基数等额分摊 $\Lambda$，即精确还原主文 [1] 中基于 $\mathrm{EI}(A\to M)$ 的源侧 Shapley 归因及目标侧对偶 Shapley 归因：
   $$
   \sum_{\substack{A\in\mathcal{P}_+(N)\\ i\in A}}\frac{\Lambda_X(A)}{|A|}
   =\mathrm{Shapley}_i\bigl(\mathrm{EI}(\cdot\to M)\bigr),
   \qquad
   \sum_{\substack{J\in\mathcal{P}_+(M)\\ j\in J}}\frac{\Lambda_Y(J)}{|J|}
   =\mathrm{Shapley}_j\bigl(\mathrm{EI}(N\to\cdot\mid\overline{\,\cdot\,})\bigr).
   \tag{9}
   $$

式（8）不仅确立了全组合分解的**强层次可加性**（对**所有**可能的划分树同时成立，而非只对某棵选定树成立），还一眼解释了此前 SPT 笔记中的一个核心理论现象：为什么树上某个节点的协同值通常会高于纯高阶连接信息 $C_m$——因为它的纤维 $\mathcal{U}_{T_X}(\alpha)$ 不仅包含最高阶子集 $\alpha$ 本身，还一并吸收了跨越该节点切口的所有低阶子集！

图 2 在三变量半加器加门控网络（$Y_1=X_1\oplus X_2,\;Y_2=X_1\land X_2,\;Y_3=X_2\land X_3$）上直观演示了这一微宏观桥接。为方便目视核对，图 2a 将七个组合排为 `1, 2, 12, 3, 13, 23, 123`，使树 `((1,2), 3)` 的根节点纤维 `{13, 23, 123}` 连续成块：
- 图 2a 中**深蓝色虚线框**圈出的右下角 $3\times 3$ 区块（纤维 $\mathcal{U}_{T_X}(123)\times\mathcal{U}_{T_Y}(123)$），内部九个原子之和精确等于图 2b 中**深蓝色虚线框**标出的树表右下角单格 $\Pi(123,123)$；同样地，图 2a 中**两组灰色虚线框**标出的 $3\times 4$ 与 $4\times 3$ 区块按对应列或行聚合，即精确生成图 2b 的最底行与最右列。
- 从物理发现看，图 2b 的 $5\times 5$ 树表虽然边缘全非负，却把门控位 $Y_3=X_2\land X_3$ 所代表的二体源协同 `23` 隐藏进了根节点 `123`；图 2a 的 $7\times 7$ 全组合表不仅明确分离出 `23` 行（行和 $+0.094\ \mathrm{bit}$）与由半加器经 $X_2$ 传导诱发的 `13` 行（行和 $+0.094\ \mathrm{bit}$），还显示出 `123` 行和的微弱负值（$-0.094\ \mathrm{bit}$）恰好记录了两对的重叠量；一旦按深蓝纤维聚合成 SPT 根节点，三者相加立刻回到严格非负的 $+0.094\ \mathrm{bit}$，目标侧列和亦完全同理。

![图 2 半加器加门控网络上 7x7 全组合表向 5x5 树表的无损层次聚合](assets/full_lattice_bilateral_20261229/fig2_coarsening_half_adder.png)

**图 2　全组合表向 SPT $\times$ RPT 树表的精确 LCA 纤维聚合（半加器加门控网络，$Y_1=X_1\oplus X_2,\;Y_2=X_1\land X_2,\;Y_3=X_2\land X_3$）。**　**a**　$7\times 7$ 全组合双侧表 $\Lambda$，行列顺序按树 `((1,2), 3)` 的纤维连续排列；深蓝虚线框标出根纤维乘积块 $\{13,23,123\}\times\{13,23,123\}$，灰色虚线框标出其余被合并的纤维条带；右侧 $\Lambda_X$ 与底侧 $\Lambda_Y$ 分别在 `123` 处标红提示微弱的重复计数扣减。　**b**　按式（8）分块求和后得到的 $5\times 5$ SPT $\times$ RPT 树表 $\Pi$，共享相同的零中心对称色标；右侧 SPT 与底侧 RPT 全部严格非负，深蓝虚线格精确等于 **a** 中深蓝 $3\times 3$ 块之和。

### 2.4 全格熵共轭对偶与非负性成立的充分域

现有工作已证明 SPT 与 RPT 的树节点满足“分组侧对调 + 熵共轭”对偶 [4]。利用熵共轭算子 $(\cdot)^*$ 的线性性，可立即将这一对偶逐原子推广到整个布尔格：在固定单侧参照宇宙上，对任意非空子集 $A$ 恒有 $[\mathrm{EI}(A\to M)]^* = \mathrm{EI}(N\to A\mid\bar A)$，因此莫比乌斯反演后的单侧全组合原子严格满足“换侧 + 熵共轭”：

$$
\text{A1 下：}\;\Lambda_X(A)=(-1)^{|A|}\operatorname{CoI}_{|A|}(\boldsymbol{x}_A\mid\boldsymbol{y}_M)\;(|A|\ge 2),\qquad
\text{A2 下：}\;\Lambda_Y(J)=+\operatorname{CoI}_{|J|}(\boldsymbol{y}_J\mid\boldsymbol{y}_{\bar J})\;(|J|\ge 2).
\tag{10}
$$

并且式（5）与式（10）直接划定了 $\Lambda$ **必然保证非负的四大稳定域**：
1. **全部 $n\times m$ 个单源×单目标叶格**：对任意 $i\in N,j\in M$，$\Lambda(\{i\},\{j\})=\mathrm{EI}(i\to j\mid\bar j)=I_q(X_i;Y_j\mid\boldsymbol{y}_{\bar j})\ge 0$ 恒成立（甚至不依赖 A1、A2）；
2. **全部一阶与二阶单侧边缘**：A1 保证 $\Lambda_X(i)=\mathrm{EI}(i\to M)\ge 0$ 且 $\Lambda_X(ij)=I_q(X_i;X_j\mid\boldsymbol{y}_M)\ge 0$；A2 保证 $\Lambda_Y(j)=\mathrm{EI}(N\to j\mid\bar j)\ge 0$ 且 $\Lambda_Y(jk)=I_q(Y_j;Y_k\mid\boldsymbol{y}_{\overline{jk}})\ge 0$；
3. **任意划分树粗粒化边缘**：由定理 3，任意 SPT 纤维和 $\xi_{T_X}(\alpha)\ge 0$，任意 RPT 纤维和 $\psi_{T_Y}(\beta)\ge 0$；
4. **独立并行机制叠加与独立擦除/翻转广播网络**：任意非负组合的独立并行 $(A\to J)$ 元机制及独立擦除广播（图 1），全表 49 格严格非负。

[返回目录](#目录)

---

## 3 非负性的理论边界：不可能定理与负原子的两类物理机制

图 2a 已经显示，在一般共用物理比特的耦合动力学中，$\Lambda$ 的部分三阶边缘与内部交叉格会出现负值。一个最自然的问题随之而来：**能否抛开莫比乌斯反演、另造一套在 7×7 网格上处处非负的分解方案，同时保留兼容性、层次可加性与真实物理意义？** 本节给出严格的否定回答，并剖析负原子的两类物理来源。

### 3.1 两层非负性不可能定理

**定理 4（全组合双侧分解的非负性不可能定理）。** 在同时满足 A1 与 A2 的有限离散系统上，关于 $\mathcal{P}_+(N)\times\mathcal{P}_+(M)$ 上的非负分解 $M(A,J)\ge 0$，存在两层递增的刚性冲突（完整证明见[附录 A](#附录-a核心定理的完整推导)）：

1. **第一层（单侧三变量子集容量冲突，即使放宽为不等式上界仍无解）**：考虑三目标奇偶校验系统 $(Y_1,Y_2,Y_3)=(X_1,\;X_2,\;X_1\oplus X_2)$（总有效信息 $2\ \mathrm{bit}$）。**不存在**任何非负七元向量 $b\in\mathbb{R}_{\ge 0}^7$ 同时满足总量闭合 $\sum_T b(T)=2$、删除损失上界 $b(j)\le\mathrm{EI}(N\to j\mid\bar j)=0$（故单目标项全零）以及单目标容量上界 $\sum_{T\ni j}b(T)\le\mathrm{EI}(N\to j)=1$（$j=1,2,3$）。原因只需一行算数：将三条单目标容量上界相加，每个两两原子被计入两次、三元原子被计入三次，得到
   $$
   2\bigl[b(12)+b(13)+b(23)\bigr]+3\,b(123)\le 3
   \quad\Longrightarrow\quad
   \sum_T b(T)\le \frac{3}{2}<2=\mathrm{EI}(N\to M).
   $$
   这一“比特槽容量缺口”具有清晰的物理含义：三路输出总共只有三个单路比特槽，却要在删去任意一路都不丢信息的前提下无损承载两比特——它们靠的是纠错码式的**三路联合校验**，而非把两份独立消息分别复制塞进目标对。随机化线性规划审计进一步确认，在 50 组随机 $3\to 3$ A1+A2 系统中，有 32 组同时满足 $\mathrm{EI}(A\to J\mid\bar J)$ 与 $\mathrm{EI}(A\to K)$ 双重上界的非负 $7\times 7$ 表直接无解。
2. **第二层（双侧非负性与因果支撑忠实性的冲突，两源三目标即出现）**：考虑两源三目标系统 $Y_1=Y_2=(X_1,X_2),\;Y_3=X_1\oplus X_2$。此时总有效信息 $2\ \mathrm{bit}$，源侧 $\mathrm{SPT}=(1,1,0)$（因 $Y_1$ 已直接暴露 $X_1,X_2$，总协同为零），目标侧 $\mathrm{RPT}$ 在 `12` 与 `123` 上各有 $1\ \mathrm{bit}$（其中 `123` 对应三路共享的 $X_1\oplus X_2$）。若强求存在全非负矩阵 $M\ge 0$ 仅满足“行和等于 SPT、列和等于 RPT”，那么由 $\mathrm{SPT}(12)=0$ 必然强迫整行 $M(12,\cdot)\equiv 0$，于是列 `123` 的 $1\ \mathrm{bit}$ 只能被迫分摊给单源行 $M(1,123)+M(2,123)=1$——**但这严重违背因果忠实性**，因为 $Y_3=X_1\oplus X_2$ 与任意单源独立（$\mathrm{EI}(1\to 3)=\mathrm{EI}(2\to 3)=0$），这 $1\ \mathrm{bit}$ 在物理上只能来自二体协同行 `12`！而在 $\Lambda$ 中，列 `123` 的唯一非零项正是 $\Lambda(12,123)=+1$，同时由 $\Lambda(12,12)=-1$ 记录了结合 $\{Y_1,Y_2\}$ 一起观测后、这份二体协同已转化为单源可读信息的事实。

### 3.2 负原子的两类物理机制：低阶重复计数扣减与联合观测将协同转为单源

定理 4 说明，$\Lambda$ 中的负值既不是估计误差，也不是有待裁剪的数学瑕疵，而是两种完全不同的物理过程在全组合布尔格上的忠实投影。图 3 用两个极简整数值三变量动力系统把这两类机制彻底分离。

![图 3 负原子的两类物理机制：低阶重复计数扣减与联合观测将协同转为单源](assets/full_lattice_bilateral_20261229/fig3_negative_mechanisms.png)

**图 3　全组合表 $\Lambda$ 中负原子的两类物理机制。**　**a**　第一类（低阶重复计数扣减）：三变量奇偶环 $Y=(X_1\oplus X_2,\;X_2\oplus X_3,\;X_1\oplus X_3)$，总有效信息 $2\ \mathrm{bit}$；深蓝虚线框标出 SPT 与 RPT 各自自动合并的三叉根纤维 $\{12,13,23,123\}$，框内全部十六格求和精确等于 $+2\ \mathrm{bit}$，行和与列和的 $-1$ 均在纤维合并后归零消解。　**b**　第二类（联合观测将协同转为单源）：三变量异或级联 $Y=(X_1,\;X_1\oplus X_2,\;X_1\oplus X_2\oplus X_3)$，总有效信息 $3\ \mathrm{bit}$；橙色虚线框标出结合 $Y_1$ 后使 $X_1\oplus X_2$ 的二体协同转化为单源信息所形成的正负零和配对（$+1$ 与 $-1$），青绿色虚线框标出结合 $Y_2$ 后使 $X_2\oplus X_3$ 的二体协同转化为单源信息所形成的正负零和配对。两面板共用零中心对称色标 $[-2,+2]$ bit，使 $+1$ 与 $-1$ 具有完全相同的视觉饱和度。

- **第一类：低阶组合的重复计数扣减（仅发生在 $|A|\ge 3$ 或 $|J|\ge 3$，图 3a）**。在三变量奇偶环 $Y=(X_1\oplus X_2,\;X_2\oplus X_3,\;X_1\oplus X_3)$ 中，系统实际只由三条二体异或构成，总有效信息为 $2\ \mathrm{bit}$，却满足任意两对之和等于第三对。源侧三个二阶行和 $\Lambda_X(12)=\Lambda_X(13)=\Lambda_X(23)=+1\ \mathrm{bit}$ 各自诚实报告“这组二元源确实能从输出中读出 $1\ \mathrm{bit}$”，但三者直接相加达到 $3\ \mathrm{bit}$、超出了系统总信息 $2\ \mathrm{bit}$，因此三阶行和 $\Lambda_X(123)=-1\ \mathrm{bit}$ 负责把三对之间重复计入的 $1\ \mathrm{bit}$ 线性相关重叠扣减回来；目标侧完全对称。值得注意的是，**图 3a 中深蓝虚线框标出的正是 SPT 与 RPT 在该系统上自动识别出的三叉根纤维** $\{12,13,23,123\}$——三条对称最小割同时切开，将三对与三元组打包为单一不可分的三叉整体，使行和与列和中的重复计数扣减在树层级自动吸收为严格非负的 $+2\ \mathrm{bit}$。
- **第二类：联合观测将高阶协同转化为单源信息（二变量即出现，形成正负零和配对，图 3b）**。在三变量异或级联 $Y=(X_1,\;X_1\oplus X_2,\;X_1\oplus X_2\oplus X_3)$ 中，整个映射一一可逆，源侧无总协同、目标侧无总冗余（行和与列和均集中在单变量，各为 $1\ \mathrm{bit}$）。但逐列观察可见清晰的逐级解码链条：
  - 在列 `1` 中，**橙色虚线框**标出一对正负零和配对：单看 $Y_2=X_1\oplus X_2$ 时，必须同时知道 $X_1$ 与 $X_2$ 才能确定输出，因此存在 $+1\ \mathrm{bit}$ 二体协同（记在 $(12,12)=+1$）；但当结合 $Y_1=X_1$ 一起观测时，已知 $X_1$ 后仅凭 $Y_2$ 就能直接读出 $X_2$，原本的二体协同随之消失（$(12,1)=-1$），等量转化为关于 $X_2$ 的单源信息（$(2,1)=+1$），同时在 $(2,12)=-1$ 处扣减 $Y_1,Y_2$ 共同读出 $X_2$ 产生的重复计数。
  - 在列 `2` 中，**青绿色虚线框**标出完全同构的下一级转化：将 $Y_2=X_1\oplus X_2$ 与 $Y_3$ 联合观测，便可直接从 $Y_3$ 中读出 $X_3$（$(3,2)=+1$ 与 $(23,2)=-1$ 正负配对），逐级把原本锁在三体异或里的全部 $3\ \mathrm{bit}$ 转化为三个单源可直接读出的信息。

### 3.3 五类双侧分解方案在基本公理上的帕累托对照

把本文的全组合双侧表 $\Lambda$ 放回当前已有的多目标信息分解谱系中，表 1 从六条核心性质出发给出定性帕累托对照，明确各自不可替代的生态位。

**表 1：五类双侧有效信息分解方案在基本公理上的定性对照**

| 方案 | 全组合遍历（$3\to 3$ 为 $7\times 7$） | 强子系统兼容性 | SPT/RPT 层次可加 | 非负性 | 因果忠实与无参唯一性 | 计算复杂度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **全组合双侧莫比乌斯表 $\Lambda$（本文核心）** | **完整遍历** | **唯一全满足**（全部 $\mathrm{EI}(A\to K)$ 与条件 EI） | **严格满足**（对一切划分树成立） | 叶×叶、1–2 阶边缘与并行网非负；重复计数扣减与协同转单源处有符号 | **严格忠实、无参唯一** | 指数 $O(2^{n+m})$（用于小规模或宏观模块级） |
| **SPT $\times$ RPT 树表 $\Pi$** [2, 3] | 仅树节点（丢失交叉子集） | 仅树节点裁剪兼容 | 树自身层次守恒 | 行和、列和与叶×叶严格非负；内部可含协同转单源负格 | 拓扑唯一（$\varepsilon=0$），但受层叠树约束 | **多项式**（Queyranne / 割树） |
| **逐行通道优化 BiEID** [5] | 仅树节点（每行树不同） | 无统一目标树与裁剪兼容 | 仅源侧满足 | **全终端非负**（另带 KL 基线） | 依赖 $C_{\mathrm{ext}}$ 通道优化与参考分布 | 指数（非次模 + 通道搜索） |
| **非负边缘耦合（如最大熵 / LP）** | 可填满 $7\times 7$ | 不满足（3 目标容量冲突） | 仅可硬凑单树边缘 | 强制全表非负 | **违背因果忠实性**（定理 4） | 多项式 LP，但优化目标非唯一 |
| **反链格 $\Phi$ID** [7] | 扩至反链格（$3\to 3$ 为 $18\times 18$） | 依赖所选冗余函数 | 与 PEID 零源冗余公理不兼容 | 多数常用测度仍含负原子 | 依赖人为选取冗余测度 | 双指数（Dedekind 数） |

表 1 给出了清晰的方法论判断：**在保持 PEID/SPT/RPT 公理体系（A1 零二源冗余、A2 零全源目标协同）的前提下，不存在“全组合遍历 + 强兼容 + 全格非负 + 因果忠实”四全的魔术矩阵**。$\Lambda$ 占据了“全组合遍历 + 强兼容 + 严格层次可加 + 因果忠实唯一”这一帕累托最优点，而 SPT/RPT 占据了“多项式复杂度 + 单侧严格非负 + 自动吸收重复计数扣减”的互补最优点。

[返回目录](#目录)

---

## 4 连续三变量动力系统与高维双尺度协议

全组合公式式（3）与式（5）仅通过子集熵（连续情形为微分熵）访问底层联合分布，因此天然适用于连续变量动力系统。在连续空间中，依据项目既定口径优先使用基于输运映射（TM）的高斯解析式或多项式/神经 TM 估计 [1]。本节以连续三变量线性高斯动力系统展示全组合双侧表在区分网络拓扑方向性上的独特分辨力，并给出向高维复杂系统推广的双尺度协议。

### 4.1 连续三变量线性高斯系统：对称扩散、有向环流与有向链

考虑三变量一步线性高斯动力系统

$$
\boldsymbol{y}=\mathbf{W}\boldsymbol{x}+\boldsymbol{\varepsilon},
\qquad
\boldsymbol{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_3),
\qquad
\boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}_3),
\tag{11}
$$

其中 $\boldsymbol{x}$ 与 $\boldsymbol{\varepsilon}$ 独立，取 $\sigma=0.5$（残差协方差对角，严格满足 A1 与 A2），仿射三角输运映射给出精确高斯互信息。我们设计三类结构递进的 $3\times 3$ 耦合矩阵：
- **无向对称扩散**（图 4a）：$\mathbf{W}=\mathbf{W}^\top$，自保持 $0.70$、两两对称耦合 $0.25$；
- **正规有向环流**（图 4b）：循环矩阵满足 $\mathbf{W}^\top\mathbf{W}=\mathbf{W}\mathbf{W}^\top$ 但 $\mathbf{W}\neq\mathbf{W}^\top$，自保持 $0.70$，沿环方向 $1\to 2\to 3\to 1$ 强耦合 $0.45$、逆环方向弱耦合 $0.05$；
- **非正规有向链**（图 4c）：下三角矩阵，自保持 $0.75$，仅存在单向边 $1\to 2$ 与 $2\to 3$（权值 $0.55$）。

![图 4 连续三变量线性高斯动力系统的 7x7 全组合双侧指纹](assets/full_lattice_bilateral_20261229/fig4_continuous_3d_gaussian.png)

**图 4　连续三变量线性高斯动力系统的 $7\times 7$ 全组合双侧表 $\Lambda$（$\sigma=0.5$，三面板共用对称零中心色标 $[-0.70,+0.70]$ bit）。**　**a**　无向对称扩散（$\mathbf{W}=\mathbf{W}^\top$）：整个 $7\times 7$ 矩阵严格对称。　**b**　正规有向环流（$1\to 2\to 3\to 1$）：行和 $\Lambda_X$ 与列和 $\Lambda_Y$ 完全相等，但表内呈鲜明的循环非对称结构。　**c**　非正规有向链（$1\to 2\to 3$）：上下游行和与列和呈反向梯度，且无三体直连的链式重叠在 `123` 边缘显出微弱负值。

对比图 4 三个面板，全组合双侧表呈现出三项单侧树无法单独给出的动力学洞见：

1. **对称扩散的精确矩阵对称性（图 4a）**：当传播算子对称（$\mathbf{W}=\mathbf{W}^\top$）且各节点读出噪声同方差时，不仅单侧 $\Lambda_X=\Lambda_Y$，整个 $7\times 7$ 双侧矩阵严格满足 $\Lambda(A,J)=\Lambda(J,A)$（证明见[附录 A.5](#a5-对称与正规线性高斯信道的矩阵对称性证明)）。对角线主导了自保持独享信息，各对与三元组均呈均匀扩散分布。
2. **正规有向环流：单侧完全“失明”，双侧清晰显影（图 4b）**：因为循环矩阵是正规矩阵（$\mathbf{W}^\top\mathbf{W}=\mathbf{W}\mathbf{W}^\top$）且具旋转对称性，其源侧全组合边缘 $\Lambda_X$ 与目标侧边缘 $\Lambda_Y$ **在全部七个位置上精确相等**（最大差异 $<10^{-14}\ \mathrm{bit}$）——换言之，单看 SPT 和 RPT 根本无法判断该网络是无向对称图还是有向环流！而 $7\times 7$ 双侧矩阵内部清晰打破了转置对称性，并揭示出连续系统中微妙的**后验消干扰（explaining away）效应**：以第一行 $X_1$ 为例，虽然 $1\to 2$ 是强直连边（$\mathrm{EI}(1\to 2)=0.174\ \mathrm{bit}$）、$1\to 3$ 几乎无直连（$\mathrm{EI}(1\to 3)=0.002\ \mathrm{bit}$），但表内却出现 $\Lambda(1,3)=+0.19\ \mathrm{bit}$ 配对 $\Lambda(1,13)=-0.17\ \mathrm{bit}$——这是因为 $Y_3$ 携带了大量 $X_3$ 信号，将 $Y_3$ 与 $Y_1=0.7X_1+0.45X_3+\varepsilon_1$ 联合观测即可从 $Y_1$ 中剥离 $X_3$ 干扰、直接读出 $X_1$，属于连续系统中的“联合观测将协同转为单源”效应；而在真实直连边方向 $1\to 2$ 上，则是 $\Lambda(1,2)=+0.15\ \mathrm{bit}$ 与 $\Lambda(1,12)=+0.04\ \mathrm{bit}$ 同为正值的直接广播。按式（6）将第一行所有含 `3` 的列求和，正负精确抵消回 $0.002\ \mathrm{bit}$。
3. **非正规有向链的上下游极化与链式重叠（图 4c）**：打破正规性后，源侧边缘沿 $1\to 2\to 3$ 单调递减（上游 $X_1$ 经级联影响多区，总输出最大），目标侧边缘精确反向递增（下游 $Y_3$ 汇集上游历史，条件删失最大）；相邻两对 `12` 与 `23` 拥有显著正值，而链上不相邻的 `13` 仅靠 $X_2$ 传递出微弱耦合，导致三阶边缘 `123` 出现 $-0.03\ \mathrm{bit}$ 的低阶重复计数扣减——准确反映出系统中只有二体链式连接、并无三体直接超边。

### 4.2 高维系统上的双尺度协同协议与适用边界

当系统规模升至几十甚至上百个变量（如全脑分区网络或区域交通网络）时，直接枚举 $(2^n-1)\times(2^m-1)$ 张表显然不可行。然而定理 3 指出了一条完全自洽的**高维双尺度协同协议**：

1. **宏观层（SPT / RPT 降维）**：在原始高维变量上，使用多项式时间的 SPT 与 RPT（配合节点自适应 Bootstrap $c=2$ [2]）识别顶层 $k$ 个不交源宏观模块 $\{G_1,\dots,G_k\}$ 与 $l$ 个不交目标宏观模块 $\{H_1,\dots,H_l\}$（通常 $k,l\in\{3,\dots,6\}$）。
2. **前提保真检查**：不交分块粗粒化**严格保持 A1 与 A2**——相互独立的微观源按不交块打包后依然相互独立；给定全源后条件独立的微观目标按不交块打包后依然条件独立。
3. **微观/介观层（宏观块上的精确全组合双侧表）**：把 $\{G_1,\dots,G_k\}$ 与 $\{H_1,\dots,H_l\}$ 视为超变量，计算全部 $(2^k-1)\times(2^l-1)$ 组合上的精确 $\Lambda$ 表。由定理 3，这张低维全组合表恰好是不可达的微观 $2^n\times 2^m$ 全表在该宏观分块布尔子格上的**精确无损粗粒化**，从而把 SPT/RPT 的可扩展性与全组合表的交叉重叠分辨力合二为一。

最后需要明确两条不可越过的**方法适用边界**：
- **违反 A2 时的边界**：若系统存在未观测共享输出噪声，或多步演化 $t\to t+\ell$（$\ell\ge 2$）中隐中间状态在给定初始全源后仍诱发输出间条件相关（$\mathrm{TC}(\boldsymbol{y}\mid\boldsymbol{x})>0$），则定理 1、定理 2 仍作为代数恒等式成立，但目标侧 RPT 的非负保证失效（式（10）需保留减项 $-\mathrm{DTC}(\boldsymbol{y}_J\mid\boldsymbol{x},\boldsymbol{y}_{\bar J})$），真实目标协同会使 RPT 节点转负。此时必须报告原始带符号残差、核对 $\mathrm{TC}(\boldsymbol{y}\mid\boldsymbol{x})$ 违背量，严禁做任何静默截零。
- **有限样本估计的容差纪律**：在样本估计（如 TM 密度拟合）下，SPT 与 RPT 的树节点及单源×单目标格的非负性审计必须显式声明原单位容差 $\tau$：落入 $[-\tau,0)$ 的数值仅记为数值零并统计次数，低于 $-\tau$ 时显式报错；而 $\Lambda$ 的高阶与交叉格在理论上允许取负，因此绝不能对其施加截断或把真实负机制误报为估计器故障。

[返回目录](#目录)

---

## 参考文献

1. Yang, M., Chang, Z., Zhou, C., Zhang, J., Fan, J. & Gu, W. *Revealing hierarchies of synergistic causal interactions in complex systems*. Manuscript (2026).
2. Queyranne, M. Minimizing symmetric submodular functions. *Mathematical Programming* **82**, 3–12 (1998).
3. Nagamochi, H. & Ibaraki, T. A note on minimizing submodular functions. *Information Processing Letters* **67**, 239–244 (1998); and *Math. Oper. Res.* **25**, 353–369 (2000).
4. Rosas, F. E., Gutknecht, A. J., Mediano, P. A. M. & Gastpar, M. Characterising high-order interdependence via entropic conjugation. *Communications Physics* **8**, 347 (2025). https://doi.org/10.1038/s42005-025-02250-7
5. Rauh, J., Banerjee, P. K., Olbrich, E., Jost, J. & Bertschinger, N. On extractable shared information. *Entropy* **19**, 328 (2017).
6. Harsanyi, J. C. A simplified bargaining model for the $n$-person cooperative game. *International Economic Review* **4**, 194–220 (1963); Grabisch, M. & Roubens, M. An axiomatic approach to the concept of interaction among players in cooperative games. *International Journal of Game Theory* **28**, 547–565 (1999).
7. Mediano, P. A. M. et al. Toward a unified taxonomy of information dynamics via integrated information decomposition. *Proceedings of the National Academy of Sciences* **122**, e2423297122 (2025).
8. Bell, A. J. The co-information lattice. *Proceedings of the 4th International Symposium on Independent Component Analysis and Blind Signal Separation (ICA 2003)*, 921–926 (2003).
9. Williams, P. L. & Beer, R. D. Nonnegative decomposition of multivariate information. *arXiv:1004.2515* (2010).

---

## 附录 A：核心定理的完整推导

### A.1 定理 1（普适条件共信息闭式）证明

先对目标侧执行布尔格莫比乌斯反演。对任意非空 $A\subseteq N$ 与 $J\subseteq M$，将 $\mathrm{EI}(A\to T\mid\bar T)=\mathrm{EI}(A\to M)-\mathrm{EI}(A\to M\setminus T)$ 代入目标侧交替和，并利用 $\sum_{\varnothing\neq T\subseteq J}(-1)^{|J|-|T|}=(-1)^{|J|-1}$：

$$
\begin{aligned}
\sum_{\varnothing\neq T\subseteq J}(-1)^{|J|-|T|}\mathrm{EI}(A\to T\mid\bar T)
&=(-1)^{|J|-1}\mathrm{EI}(A\to M)-\sum_{\varnothing\neq T\subseteq J}(-1)^{|J|-|T|}\mathrm{EI}(A\to M\setminus T)\\
&=-\sum_{T\subseteq J}(-1)^{|J|-|T|}\bigl[I_q(\boldsymbol{x}_A;\boldsymbol{y}_{\bar J})+I_q(\boldsymbol{x}_A;\boldsymbol{y}_{J\setminus T}\mid\boldsymbol{y}_{\bar J})\bigr].
\end{aligned}
$$

令 $W=J\setminus T$（于是 $|J|-|T|=|W|$），第一项常数 $I_q(\boldsymbol{x}_A;\boldsymbol{y}_{\bar J})$ 的交替和为零，余下

$$
-\sum_{\varnothing\neq W\subseteq J}(-1)^{|W|}I_q(\boldsymbol{x}_A;\boldsymbol{y}_W\mid\boldsymbol{y}_{\bar J})
=\sum_{\varnothing\neq W\subseteq J}(-1)^{|W|-1}\bigl[H(\boldsymbol{y}_W\mid\boldsymbol{y}_{\bar J})-H(\boldsymbol{y}_W\mid\boldsymbol{x}_A,\boldsymbol{y}_{\bar J})\bigr]
=\operatorname{CoI}_{|J|+1}\!\bigl(\boldsymbol{x}_A,(Y_j)_{j\in J}\mid\boldsymbol{y}_{\bar J}\bigr).
$$

再对该式沿源侧 $S\subseteq A$ 施加布尔格莫比乌斯反演。记 $\mathcal{Y}_J=(Y_j)_{j\in J}$ 与 $C=\boldsymbol{y}_{\bar J}$，利用 $\operatorname{CoI}_{|J|+1}(\boldsymbol{x}_S,\mathcal{Y}_J\mid C)=\operatorname{CoI}_{|J|}(\mathcal{Y}_J\mid C)-\operatorname{CoI}_{|J|}(\mathcal{Y}_J\mid\boldsymbol{x}_S,C)$ 及 $\sum_{\varnothing\neq S\subseteq A}(-1)^{|A|-|S|}=(-1)^{|A|-1}$，得到

$$
\begin{aligned}
\Lambda(A,J)
&=(-1)^{|A|-1}\operatorname{CoI}_{|J|}(\mathcal{Y}_J\mid C)
 -\sum_{\varnothing\neq S\subseteq A}(-1)^{|A|-|S|}\operatorname{CoI}_{|J|}(\mathcal{Y}_J\mid\boldsymbol{x}_S,C)\\
&=(-1)^{|A|-1}\sum_{S\subseteq A}(-1)^{|S|}\operatorname{CoI}_{|J|}(\mathcal{Y}_J\mid\boldsymbol{x}_S,C)
=(-1)^{|A|-1}\operatorname{CoI}_{|A|+|J|}\!\bigl((X_i)_{i\in A},(Y_j)_{j\in J}\mid\boldsymbol{y}_{\bar J}\bigr).
\end{aligned}
$$

最后一步由条件共信息关于增加变量 $\boldsymbol{x}_A$ 的容斥展开直接成立。全过程未用到 A1 或 A2。$\square$

### A.2 定理 2（强兼容性与唯一性）证明

在有限布尔偏序集 $(\mathcal{P}_+(N),\subseteq)$ 上，向上求和算子与莫比乌斯反演算子互为精确逆，其张量积在乘积格 $\mathcal{P}_+(N)\times\mathcal{P}_+(M)$ 上亦然。由此立得式（6）的第一条等式以及唯一性。对于第二条等式，任取 $K\subseteq M$ 并记 $J=\bar K=M\setminus K$；因任意非空 $T\subseteq M$ 满足 $T\cap K\neq\varnothing$ 当且仅当 $T\not\subseteq\bar K$，故

$$
\sum_{\varnothing\neq S\subseteq A}\sum_{T\cap K\neq\varnothing}\Lambda(S,T)
=\sum_{\varnothing\neq S\subseteq A}\sum_{T\in\mathcal{P}_+(M)}\Lambda(S,T)
 -\sum_{\varnothing\neq S\subseteq A}\sum_{\varnothing\neq T\subseteq\bar K}\Lambda(S,T)
=\mathrm{EI}(A\to M)-\mathrm{EI}(A\to\bar K\mid K)
=\mathrm{EI}(A\to K).
$$

$\square$

### A.3 定理 3（划分树 LCA 纤维聚合与 Shapley 归因）证明

对树 $T_X$ 的任意节点 $\alpha\in V(T_X)$，其直接子节点 $c\in\mathrm{ch}_{T_X}(\alpha)$ 两两互不相交，因此非空子集族 $\{\mathcal{P}_+(c):c\in\mathrm{ch}_{T_X}(\alpha)\}$ 两两互不相交且均包含于 $\mathcal{P}_+(\alpha)$。从而指示函数满足精确等式

$$
\mathbf{1}_{\mathcal{U}_{T_X}(\alpha)}=\mathbf{1}_{\mathcal{P}_+(\alpha)}-\sum_{c\in\mathrm{ch}_{T_X}(\alpha)}\mathbf{1}_{\mathcal{P}_+(c)}.
$$

目标树节点 $\beta\in V(T_Y)$ 同理。将两条指示函数等式作张量积并与 $\Lambda$ 求内积，代入定理 2 的第一条等式即得

$$
\sum_{S\in\mathcal{U}_{T_X}(\alpha)}\sum_{T\in\mathcal{U}_{T_Y}(\beta)}\Lambda(S,T)
=\mathrm{EI}(\alpha\to\beta\mid\bar\beta)
 -\sum_c\mathrm{EI}(c\to\beta\mid\bar\beta)
 -\sum_d\mathrm{EI}(\alpha\to d\mid\bar d)
 +\sum_{c,d}\mathrm{EI}(c\to d\mid\bar d)
=\Pi_{T_X,T_Y}(\alpha,\beta).
$$

令 $\beta=M$ 并对全部 $\beta'\in V(T_Y)$ 求和，由 $\mathcal{P}_+(M)=\bigsqcup_{\beta'}\mathcal{U}_{T_Y}(\beta')$ 立得 $\sum_{S\in\mathcal{U}_{T_X}(\alpha)}\Lambda_X(S)=\mathrm{EI}(\alpha\to M)-\sum_c\mathrm{EI}(c\to M)=\xi_{T_X}(\alpha)$（在 A1 下等于条件总相关 $\mathrm{TC}\ge 0$）；目标侧同理得 $\psi_{T_Y}(\beta)$（在 A2 下等于条件对偶总相关 $\mathrm{DTC}\ge 0$）。对于式（9），$\Lambda_X(A)$ 即集合函数 $A\mapsto\mathrm{EI}(A\to M)$ 的 Harsanyi 股息，由标准恒等式 $\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!(n-|S|-1)!}{n!}[\mathrm{EI}(S\cup\{i\}\to M)-\mathrm{EI}(S\to M)]=\sum_{A\ni i}\Lambda_X(A)/|A|$ 即证，目标侧完全对称。$\square$

### A.4 定理 4（两层非负性不可能定理）证明

1. **三目标容量冲突**：在 $(Y_1,Y_2,Y_3)=(X_1,X_2,X_1\oplus X_2)$ 中，$\mathrm{EI}(N\to M)=2$，任意单目标 $\mathrm{EI}(N\to j)=1$，且删去任意一路仍由其余两路确定全部输入，故 $\mathrm{EI}(N\to j\mid\bar j)=0$。任何满足 $b\ge 0$ 及两条上界的向量必有 $b(1)=b(2)=b(3)=0$，且将三条单目标不等式相加得 $2[b(12)+b(13)+b(23)]+3b(123)\le 3$，从而总和 $\le 3/2<2$，与闭合矛盾。
2. **因果忠实性冲突**：在 $Y_1=Y_2=(X_1,X_2),\;Y_3=X_1\oplus X_2$ 中，$\mathrm{EI}(1\to M)=\mathrm{EI}(2\to M)=1,\;\mathrm{EI}(12\to M)=2$，故 $\mathrm{SPT}=(1,1,0)$；目标侧 $\mathrm{EI}(N\to 12\mid 3)=1,\;\mathrm{EI}(N\to 123)=2$，单目标删除损失全零，故列 `123` 的 RPT 值为 $+1$。若 $M\ge 0$ 满足行和等于 SPT，则行 `12` 必全为零，于是列 `123` 只能由 $M(1,123)+M(2,123)=1$ 承担，强行把至少一侧正份额归给单源 $X_i$ 与含 $Y_3$ 的目标组 `123`，与 $\mathrm{EI}(1\to 3)=\mathrm{EI}(2\to 3)=0$ 矛盾。$\square$

### A.5 对称与正规线性高斯信道的矩阵对称性证明

考虑一步线性高斯信道 $\boldsymbol{y}=\mathbf{W}\boldsymbol{x}+\sigma\boldsymbol{\varepsilon}$，其中 $\boldsymbol{x},\boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_n)$ 相互独立，记 $\gamma=\sigma^{-2}$。对任意 $A,K\subseteq N$，输出子块 $\boldsymbol{y}_K$ 的边缘协方差为 $\sigma^2(\mathbf{I}+\gamma\mathbf{W}_{K,:}\mathbf{W}_{K,:}^\top)$；给定 $\boldsymbol{x}_A$ 后，仅余独立输入 $\boldsymbol{x}_{\bar A}$ 与噪声 $\boldsymbol{\varepsilon}_K$ 贡献方差，故条件协方差为 $\sigma^2(\mathbf{I}+\gamma\mathbf{W}_{K,\bar A}\mathbf{W}_{K,\bar A}^\top)$。由高斯微分熵公式得

$$
2\,\mathrm{EI}(A\to K)
=\log_2\det\!\bigl(\mathbf{I}+\gamma\mathbf{W}_{K,:}\mathbf{W}_{K,:}^\top\bigr)
 -\log_2\det\!\bigl(\mathbf{I}+\gamma\mathbf{W}_{K,\bar A}\mathbf{W}_{K,\bar A}^\top\bigr).
$$

将 $K=M$ 与 $K=\bar J$ 两式相减，并对第二项应用 Weinstein–Aronszajn 恒等式 $\det(\mathbf{I}+\gamma\mathbf{W}_{:,\bar A}\mathbf{W}_{:,\bar A}^\top)=\det(\mathbf{I}+\gamma\mathbf{W}_{:,\bar A}^\top\mathbf{W}_{:,\bar A})$，即得对**任意**矩阵 $\mathbf{W}$ 均精确成立的四项对数行列式公式：

$$
\begin{aligned}
2\,\mathrm{EI}(A\to J\mid\bar J)
&=\log_2\det(\mathbf{I}+\gamma\mathbf{W}\mathbf{W}^\top)
 -\log_2\det(\mathbf{I}+\gamma\mathbf{W}_{:,\bar A}^\top\mathbf{W}_{:,\bar A})\\
&\quad -\log_2\det(\mathbf{I}+\gamma\mathbf{W}_{\bar J,:}\mathbf{W}_{\bar J,:}^\top)
 +\log_2\det(\mathbf{I}+\gamma\mathbf{W}_{\bar J,\bar A}\mathbf{W}_{\bar J,\bar A}^\top).
\end{aligned}
$$

由此立得两条对称性结论：
1. **实对称矩阵（$\mathbf{W}=\mathbf{W}^\top$）**：此时 $\mathbf{W}_{:,\bar A}^\top\mathbf{W}_{:,\bar A}=\mathbf{W}_{\bar A,:}\mathbf{W}_{\bar A,:}^\top$ 且 $(\mathbf{W}_{\bar J,\bar A})^\top=\mathbf{W}_{\bar A,\bar J}$，故上式在交换 $(A,J)\leftrightarrow(J,A)$ 下严格不变，从而 $\mathrm{EI}(A\to J\mid\bar J)=\mathrm{EI}(J\to A\mid\bar A)$，经莫比乌斯反演立得 $\Lambda(A,J)=\Lambda(J,A)$。
2. **一般正规矩阵（$\mathbf{W}^\top\mathbf{W}=\mathbf{W}\mathbf{W}^\top$）**：注意到 $\mathbf{W}_{:,\bar A}^\top\mathbf{W}_{:,\bar A}=(\mathbf{W}^\top\mathbf{W})_{\bar A,\bar A}$ 与 $\mathbf{W}_{\bar A,:}\mathbf{W}_{\bar A,:}^\top=(\mathbf{W}\mathbf{W}^\top)_{\bar A,\bar A}$ 分别是两者的同位置主子矩阵，因而在正规条件下逐元相等。令 $J=N$（$\bar J=\varnothing$）或 $A=N$（$\bar A=\varnothing$）消去末项后，立得 $\mathrm{EI}(A\to N)=\mathrm{EI}(N\to A\mid\bar A)$，故单侧全组合边缘严格一致（$\Lambda_X(A)=\Lambda_Y(A)$）；而当 $\mathbf{W}\neq\mathbf{W}^\top$ 时，末项中的混合子块 $\mathbf{W}_{\bar J,\bar A}$ 一般与 $\mathbf{W}_{\bar A,\bar J}$ 奇异值不同，因此 $\Lambda(A,J)\neq\Lambda(J,A)$。$\square$

---

## 附录 B：数值核验、算例详表与方法一致性记录

### B.1 完整数值审计汇总

全部定量校验与四张正文档图均由单脚本 [`verify_and_plot.py`](../../experiments/full_lattice_bilateral/verify_and_plot.py) 生成，完整原始 JSON 结果见 [`audit_results.json`](../../experiments/full_lattice_bilateral/audit_results.json)。所有 PEID/SPT/RPT 非负性审计统一在 bit 单位下采用显式容差 $\tau=10^{-12}\ \mathrm{bit}$，全程未执行任何 `max(0, ·)` 静默截断。

| 审计项目（种子 `20261229`，单位 bit） | 样本 / 评估规模 | 最大绝对误差 | 最小值 / 违背审计（$\tau=10^{-12}$ bit） |
| :--- | :--- | :---: | :--- |
| 全部 49 元独热电路验证（式 2） | 49 套电路 $\times 49$ 格 | $0.00$ | 精确独热，0 串扰 |
| 独立擦除广播闭式（式 1，$\boldsymbol\epsilon=(0.2,0.3,0.5)$） | 49 格 | $4.44\times 10^{-15}$ | 全非负 |
| 定理 1 普适条件共信息闭式（50 组随机 A1+A2） | 2,450 格 | $1.22\times 10^{-14}$ | — |
| 定理 1 非 A1/A2 一般联合分布验证（10 组随机） | 490 格 | $1.31\times 10^{-14}$ | — |
| 定理 2 双重强兼容性（$\mathrm{EI}(A\to J\mid\bar J)$ 与 $\mathrm{EI}(A\to K)$） | 各 2,450 项 | $0.00$ / $1.11\times 10^{-16}$ | — |
| 定理 3 划分树 LCA 纤维聚合（$3\to 3$ 与 $4\to 4$） | 200 张树表 + $4\to 4$ | $1.11\times 10^{-16}$ / $0.00$ | SPT 最小 $4.30\times 10^{-4}$，RPT 最小 $2.08\times 10^{-4}$；容差内负值 0，越界 0 |
| 定理 3 双侧 Shapley 归因一致（源侧 / 目标侧） | 各 150 项 | $2.22\times 10^{-16}$ / $1.67\times 10^{-16}$ | — |
| 非负域审计（叶×叶 / 1–2 阶源缘 / 1–2 阶目标缘） | 450 / 300 / 300 项 | — | 最小值均 $>2.5\times 10^{-5}$；容差内负值 0，越界 0 |
| 随机系统负原子分布与双上界非负 LP 可行率 | 50 组随机 $3\to 3$ | — | 3 阶负边缘：源 9/50、目标 32/50；双上界非负 LP 仅 18/50 可行 |
| 全格熵共轭验证（$n=4$ 随机分布） | 15 个非空子集 | $4.44\times 10^{-16}$ | — |
| 连续线性高斯对称性（对称阵 / 正规循环阵） | $7\times 7$ 矩阵 | 对称差 $6.22\times 10^{-15}$ | 循环阵边缘差 $5.33\times 10^{-15}$，内部最大非对称 $0.2265\ \mathrm{bit}$ |

### B.2 半加器加门控网络 7×7 全表精确数值（图 2a 数据溯源）

表 B1 留存图 2a 全部 49 个单元及边缘的 6 位小数精确值（单位 bit，行列顺序对应树 `((1,2), 3)` 的纤维分组，原始数据见 `audit_results.json` 的 `fig2_half_adder` 字段）。

| 源 $A$ \ 目标 $J$ | `1` | `2` | `12` | `3` | `13` | `23` | `123` | 行和 $\Lambda_X$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 0.262483 | 0.344361 | 0.048795 | 0.155639 | −0.073761 | 0.155639 | −0.237517 | **0.655639** |
| `2` | 0.106844 | 0.344361 | −0.106844 | 0.155639 | 0.081878 | 0.155639 | −0.081878 | **0.655639** |
| `12` | 0.237517 | −0.344361 | 0.451205 | −0.155639 | 0.073761 | −0.155639 | 0.237517 | **0.344361** |
| `3` | 0.012483 | 0.094361 | −0.012483 | 0.405639 | −0.012483 | −0.094361 | 0.012483 | **0.405639** |
| `13` | 0.081878 | −0.094361 | 0.106844 | 0.094361 | −0.081878 | 0.094361 | −0.106844 | **0.094361** |
| `23` | −0.012483 | −0.094361 | 0.012483 | 0.094361 | 0.012483 | 0.094361 | −0.012483 | **0.094361** |
| `123` | −0.081878 | 0.094361 | −0.106844 | −0.094361 | 0.081878 | −0.094361 | 0.106844 | **−0.094361** |
| **列和 $\Lambda_Y$** | **0.606844** | **0.344361** | **0.393156** | **0.655639** | **0.081878** | **0.155639** | **−0.081878** | **2.155639** |

### B.3 手稿依据与方法一致性记录

- **主稿依据**：本次工作于 2026-12-29 重新核查 Zotero 本地库，旧定位键 `P6UJCVG8` 返回无条目；按题名检索确认唯一现行主稿 *Revealing hierarchies of synergistic causal interactions in complex systems*（父条目键 `DZZXBW2T`，PDF 附件键 `FSBREXXW`，21 页，入库时间 `2026-12-14T00:07:32Z`，无独立稿号，同条目下未见补充材料附件）。核对了 Methods 第 13–15 页式（4）–（14）（共同因子化干预下的有效信息、二源 PEID 零冗余命题、总协同 $\Xi$、层次可加性、二叉 SPT 切分与 Queyranne 求解，以及式（14）的分组 Shapley 归因）。
- **SPT/RPT 与双侧对照**：对照了相邻研究项目的最新 SPT 规范稿、目标侧条件 EI 与 RPT 笔记、条件独立双侧分解稿与网络扩散双侧笔记。本文新增内容为全组合布尔格表 $\Lambda$ 的普适共信息闭式（定理 1）、无条件双侧兼容性（定理 2）、对任意划分树的 LCA 纤维聚合与 Shapley 桥接（定理 3）、两层非负性不可能定理（定理 4）、独立擦除广播物理基、对称/正规连续高斯双侧分辨及高维双尺度协议；未将其归给原主稿。
- **尚未覆盖范围**：本次未修改公开工具箱 `src/eid` 接口，亦未在真实脑网络或气候模型上开展有限样本 TM 估计实验；本文数值核验限于精确有限离散概率表与解析线性高斯通道。

[返回目录](#目录)
