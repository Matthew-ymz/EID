# EID / PEID–SPT 的机器学习可解释性调研

2026 年 11 月 15 日

## 结论

**建议降低 SPT 硬结构蒸馏的优先级。新课题先做冻结模型的失效诊断。** 问题是，在同样的查询预算下，EID 能否更快找到会造成预测失效的变量组。若直接消融或基于损失的归因已经能同样快地定位，就放弃这个解释方向。MFE 的扩展教师查询池把普通学生的 nRMSE 从 **0.163 降到 0.106**，改善约 **35.2%**。残差 SPT 与残差随机树分别为 **0.177、0.178**，配对收益的调整后区间为 **[−0.005, 0.006]**，排除了预设的 0.020 收益。四变量终点饱和，八变量因普通基线饱和停在开发阶段。 [MFE 诊断](../../experiments/spt_distillation/mfe_failure_diagnosis_report.md) · [四变量](../../experiments/spt_distillation/teacher_only_analysis.md) · [八变量](../../experiments/spt_distillation/eight_variable_report.md)

**已有工作覆盖了高阶归因、特征分组、模态捷径诊断和分解指导的输入筛选。** Shapley–Taylor 和 Faith-Shap 能给高阶组合分配贡献，iShap 能从模型预测中发现有用的组，SURD 已用协同项选湍流预测输入，Sensory PID 已用模态置换检验模型依赖。当前 EID 的区别是，在固定目标、提前期和共同独立干预下，估计全局信息量并组织成树。它不适合直接回答单次预测被某组推高多少、哪个内部电路实现了该计算，或真实系统干预会怎样。 [Shapley–Taylor](https://proceedings.mlr.press/v119/sundararajan20a.html) · [Faith-Shap](https://jmlr.org/papers/v24/22-0202.html) · [iShap](https://vreeken.groups.cispa.de/prj/ishap/) · [SURD 预测](https://doi.org/10.1108/HFF-09-2025-0715) · [Sensory PID](https://proceedings.mlr.press/v306/fang26x.html) · [EID 方法契约](../method_contract.md)

### 候选问题，按优先级

1. **用更少查询定位失效组。** 复用冻结 MFE 教师和已有轨迹，用独立干预给等大小输入组排序，再在留出的轨迹和故障类型上测实际误差增量。与直接组消融、组 SAGE、同池 SURD 比，主指标是找回高损失组所需的前向次数。无需训练。优势若只出现在离开物理可达区域的输入上，或查询数持平，停止。
2. **固定输入预算时，解释能否指导保留哪些组。** 在一项有可信缺测协议的现成预测任务上，比同样输入数下的测试误差，或同样误差下的输入数。强对照是组损失贪心、允许成对加入的条件互信息和 SURD。若实测预算曲线相当，或优势只在任意填充值下成立，停止。
3. **同等解释规模下，树能否更忠实地概括模型。** 在已知函数和冻结网络上，比较 SPT、iShap、Archipelago 和高阶 Shapley。分别评估已知组恢复、未见干预下对模型响应的概括和重采样稳定性。若收益只在预设的树状真值出现，或同等规模下达不到更好忠实性，结束结构线。

## 附录 A　核心文献比较

检索截至 2026 年 11 月 15 日。重点查 2023–2026 年的原论文，保留直接决定对照设计的早期工作。表中共 12 篇核心论文，均查读了与本问题有关的方法或实验原文。“全文”指查读相关章节，表中数值为作者报告。比较论文结果时保留其各自的估计对象和评估协议。

| 原论文和复现入口 | 解释对象与方法 | 实验、强对照、收益及限制 | 与 EID 的关系 |
| --- | --- | --- | --- |
| **1. Martínez-Sánchez 等，SURD，*Nature Communications* 2024。** [全文及补充材料](https://pmc.ncbi.nlm.nih.gov/articles/PMC11530654/) · [代码](https://github.com/Computational-Turbulence-Group/SURD) | 将过去观测对未来量的互信息拆成独有、冗余、协同。 | 正文对照条件 Granger、条件传递熵、CCM、PCMCI，以已知函数依赖判定。附录 S6 另对不同输入组合训练 LSTM。正文的结构基准衡量识别关系，预测收益看 S6 的另行验证。 | 最直接的信息分解对照。原始观测 SURD 与独立模型干预 EID 的分布不同。可将 SURD 应用到同一模型查询池，另报告观测版，并按信息估计器做敏感性检查。 |
| **2. Martínez-Sánchez 与 Lozano-Durán，SURD 湍流预测，2026。** [正式 DOI](https://doi.org/10.1108/HFF-09-2025-0715) · [全文 §2–4](https://arxiv.org/html/2509.25065v1) · [代码](https://github.com/ALD-Lab/Causal-Forecast) | 用 MINE 估计各输入组对未来壁面剪切应力的信息，再用 SURD 筛输入。 | 图 8、10、12 比较同类 CNN 的单组和双组输入。协同案例的相对均方误差为 0.32、0.26 和 0.19。冗余案例为 0.21、0.22 和 0.22。支持指定组合的增益与减输入，证据来自受控 DNS 案例。 | 已覆盖“用协同挑预测变量”。EID 须额外证明预算效率、跨环境迁移或对冻结模型的定位收益。 |
| **3. Westphal 等，PIDF，AISTATS 2025。** [正式页](https://proceedings.mlr.press/v258/westphal25a.html) · [全文 §4–7](https://arxiv.org/html/2405.19212) · [复现包](https://github.com/c-s-westphal/PIDF) | 对数据中的每个特征报告边际 MI、协同与冗余指标，据最大条件信息及冗余筛掉重复特征。 | 表 1 在论文的合成真值任务里比逐步 CMI、TERC 更完整地恢复有效特征，包括几个纯协同情形。实测数据侧重解释，其表现随估计器和候选子集搜索而变。 | 选特征的强对照。它解释数据—标签的关系，给每个变量的统计量，输出范围与模型干预树不同。 |
| **4. Wollstadt 等，CMI 特征筛选，JMLR 2023。** [正式页与全文 §3–5](https://jmlr.org/papers/v24/21-0482.html) · [作者工具的估计器](https://pwollstadt.github.io/IDTxl/html/idtxl_estimators.html) | PID 给出相关性和冗余的含义。逐步用条件互信息估计候选对已选集合的新增信息。 | 用加性、乘性交互和特征选择基准与无条件 MI 比较。已选集有合适搭档时 CMI 能体现协同。纯协同且初始无单变量信号时，单变量前向筛选可能漏掉，实验应加成对候选。 | 简洁而直接的筛选对照。新增信息包括独有和协同贡献。 |
| **5. Covert 等，SAGE，NeurIPS 2020。** [全文 §2–5](https://papers.neurips.cc/paper_files/paper/2020/file/c7bf0b7c1a86d5eb3be2c722cf2cf746-Paper.pdf) · [代码](https://github.com/iancovert/sage) | 用子集预测风险的减少定义合作博弈，再分摊到特征。缺失特征理论上按条件分布边缘化，可预先把传感器组设为玩家。 | 作者讨论准确率与缺失变量，并展示相对逐样本计算 loss SHAP 的采样效率。实践中条件分布估计成本须单独计入。标准 SAGE 输出一组加和贡献，交互收益分摊到玩家，显式组间交互可在同一损失博弈上另算。 | 定位实际性能退化时目标更直接。用同一填补、同样前向预算比较，另保留不需标签的 EID 版本。 |
| **6. Sundararajan 等，Shapley–Taylor，ICML 2020。** [正式页及全文 §2–5](https://proceedings.mlr.press/v119/sundararajan20a.html) · [shapiq 实现](https://github.com/mmschlk/shapiq) | 将给定基准下的输出或一般集合函数分解到指定最高阶。并列比较经典 Shapley interaction。 | 解析函数与模型案例阐明两种指数怎样分配交互。指定最高阶会影响更高阶成分的归属，结果也受值函数和缺失语义影响。 | 能处理高阶组合。预测值博弈里的带符号贡献与 EID 的 nats 不能逐项当作同一真值。 |
| **7. Tsai 等，Faith-Shap，JMLR 2023。** [全文 §4–6、附录](https://jmlr.org/papers/v24/22-0202.html) · [回归估计示例](https://shapiq.readthedocs.io/en/latest/auto_examples/approximators/plot_regression_fsii.html) | 用带公理约束的低阶多项式近似合作博弈，分配各阶贡献。 | 对照 Shapley–Taylor、经典 SI、Integrated Hessians、Archipelago，在数据和模型案例中比较近似及排序。忠实性相对于所选集合函数、加权误差与截断阶数。 | 可用相同查询建立预测或损失博弈，也可将同一 EI 表输入作控制，用来区分信息度量与树搜索的作用。 |
| **8. Muschalik 等，shapiq，NeurIPS 2024。** [正式页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb3a9313405e2d4175a5a3cfcd49999b-Abstract-Datasets_and_Benchmarks_Track.html) · [全文 §3–4](https://arxiv.org/html/2410.01649) · [代码与基准](https://github.com/mmschlk/shapiq) | 支持任意阶的 Shapley 交互与多种博弈，可分别用边缘与条件填补。 | 比较预算变化下各估计器对可枚举博弈真值的误差，结果随博弈和预算变动。其一次博弈评估可能需要多次模型前向。 | 同预算实验宜复用现成估计器。EID 的每节点代价查询数与 shapiq 的预算数字不能直接相除。 |
| **9. Tsang 等，Archipelago，NeurIPS 2020。** [全文 §3–5](https://proceedings.neurips.cc/paper/2020/file/443dec3062d0286986e21dc0631734c9-Paper.pdf) · [代码](https://github.com/mtsang/archipelago) | 用混合有限差分检测局部非加性，再合并重叠的边成不相交组并给组归因。合并可形成高阶组。 | 合成检测对比 NID、SI、STI、Integrated Hessians。模型案例中图像分段归因 AUC 为 0.919，STI 为 0.626，标签来自该实验的分段代理。检测受基准输入、检测上下文和合并规则影响。 | 强组检测对照。重叠边可能被并成大组。EID 同样需要检验树约束处理重叠组时的误报。 |
| **10. Xu 等，iShap，KDD 2025。** [全文 §4–5](https://vreeken.groups.cispa.de/pubs/2025/ishap-xu%2Ccueppers%2Cvreeken.pdf) · [项目和复现包](https://vreeken.groups.cispa.de/prj/ishap/) | 根据局部预测学习互不重叠的特征分组，用分组 Shapley 给出简洁解释。 | 合成组恢复优于文中 nShap，真实数据在该遮挡验证下比 Shap、nShap、LIME 更能近似模型输出。贪心版拓宽了维数范围。遮挡语义与互不重叠的分区假设限制解释。 | 接近“少量组忠实概括模型”的目标。若 EID 只在同预算下给出类似的组，增量有限。 |
| **11. Chen 等，Diamond，*Nature Machine Intelligence* 2025。** [正式 DOI](https://doi.org/10.1038/s42256-025-01086-8) · [全文 §2、§4](https://arxiv.org/html/2408.17016) · [代码与数据入口](https://github.com/batmen-lab/diamond) | 利用 model-X knockoffs 和非加性效应提取来筛选有统计证据的交互。 | 多个合成函数和模型下评估 FDR、检出力、AUC。模拟目标 FDR 为 0.2，简单套用原交互分数的消融会失去控制。高阶真值拆成对来评分。完整流程涉及带 knockoff 的拟合，保证依赖负对照条件。 | 对误发现率主张很关键。当前冻结模型筛查可用两两非加性检测作对照，不能把简化版叫作完整 Diamond 或借用其 FDR 保证。 |
| **12. Fang 等，Sensory PID，ICML 2026。** [正式页](https://proceedings.mlr.press/v306/fang26x.html) · [全文及附录](https://arxiv.org/html/2606.00959) | 以语言条件化的决策分布分析音视频独有、冗余和协同。模态置换与指令扰动核对视觉偏重，另用局部评分指导图文 LoRA 样本加权。 | 在 MUSIC-AVQA 上比较视觉、听觉和融合子集。arXiv 全文的独立 LoRA 试验中，MMStar 比均匀加权高 2.3 个百分点，比模态消融选样高 1.3 个百分点，95% 区间为 [0.2, 2.4]。MMMU 和 PMC-VQA 较均匀加权略降。复现协议见附录 H，未核实公开实现。 | 已覆盖“找捷径再修复”。EID 若用于这类任务，需证明更多输入组时的跨故障定位或查询优势。 |

### 与候选最接近的补充对照

- **Owen / Partition SHAP。** 归因服从给定的嵌套联盟结构，树可由相关性构造。官方实现说明，平衡树下精确计算可达二次复杂度。应将相关性树、随机树和 EID 树放到同一个分组归因或决策环节评估，才能检验分组来源的价值。**NID** 从 MLP 权重与非线性路径检测多阶交互，在合成数据上比较了高阶召回和耗时，适合权重可读的 MFE 教师。单列权重访问权限和耗时，不能因它不用前向查询就把它排除。 [PartitionExplainer 文档](https://shap.readthedocs.io/en/latest/generated/shap.PartitionExplainer.html) · [O-Shap 全文](https://arxiv.org/html/2602.17107) · [NID 全文 §4–5](https://arxiv.org/pdf/1705.04977) · [NID 代码](https://github.com/mtsang/neural-interaction-detection)
- **Liang 等的多模态 PID。** 用离散化估计与 BATCH 比较数据具备的交互和模型实际捕获的交互，并用合成基准和多场景案例评估模型选择。其区分数据与模型的设计值得沿用，估计仍受预处理、模型与分布制约。**Yang 等的 LSMI** 已将逐样本分解用于样本划分、蒸馏和集成。这里核对了其正式摘要与代码，未复核应用的数值。 [Liang 等全文 §3–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/575286a73f238b6516ce0467d67eadb2-Paper-Conference.pdf) · [PID 代码及模型选择 notebook](https://github.com/pliang279/PID) · [LSMI 正式摘要](https://proceedings.mlr.press/v267/yang25aj.html) · [LSMI 代码](https://github.com/GeWu-Lab/LSMI_Estimator)
- **解释失效的直接对照。** Masood 等（2026）比较置信度、遮挡和 TreeSHAP。在控制的表格漂移中，置信度的逐样本错误 AUROC 为 0.8664，解释波动为 0.5752。归因分布漂移在批次层面与实测误差的相关为 0.6808，高于平均不确定性的 0.6132。说明逐样本告警和批次定位是两项不同的任务。**Richter 等的 SIS** 在冻结编码器下用固定探针比较融合与最强单模态表示，适合当作“融合是否带来可用信号”的简单对照。 [Masood 等全文](https://doi.org/10.1007/s44163-026-02012-6) · [Richter 等正式论文](https://doi.org/10.1038/s42256-026-01328-3)
- **机制与因果解释。** Geiger 等用交换干预检验高层候选机制对低层模型响应的预测准确度，依赖可访问的内部状态及事先定义的对齐。Heskes 等的 Causal Shapley 以外部因果结构定义干预博弈并区分直接、间接贡献。当前 EID 黑盒输入查询回答的是模型输入—输出层面的问题。若要提出内部计算机制，用交换干预核证。若要外推真实系统，需相应的因果假设或实验。 [Causal Abstraction 全文 §3](https://jmlr.org/papers/v26/23-0058.html) · [pyvene](https://github.com/stanfordnlp/pyvene) · [Causal Shapley Values 全文](https://arxiv.org/abs/2011.01625)

## 附录 B　最小验证与退出条件

以下用于决定是否值得另立实验方案。20% 和 80% 是建议的初筛门槛，需在看测试结果前按故障代价与任务需要确认。全部方法用相同的预测目标、提前期、候选组粒度和预算；依模型输出拟合的解释与用标签的对照分别报告。

| 优先级 | 最小实验 | 主指标与最近对照 | 风险与停止条件 |
| --- | --- | --- | --- |
| **1　冻结模型的失效组定位** | 冻结 MFE 教师，以提前期 20 的一个预定标量输出为起点。开发轨迹先锁定一组有明确缺测机制的等大小变量组和填补规则。先在同一独立干预池对等大小的候选组按组内 $\Xi$ 排序，并与按联合 EI 或给定余下输入的条件互信息排序比较。再单独检验 SPT 能否缩小需要检查的候选组。用留出轨迹的真实目标，逐组遮挡或恢复，得到每个组的实际误差增量。再换一个未参与排序的故障类型或强度。若要立项，再用第二个冻结任务检验，优先选有公开检查点及故障协议的案例。 | 主要看找回最高损失组的 80% 所需实际前向次数，建议至少省 20%。同时报预算—召回曲线、AUCPR、误排序及按整条轨迹配对区间。对照为少量开发样本上的直接组消融、组 SAGE 或用损失值函数的高阶 shapiq、同查询池 SURD。固定候选池做排序消融，另比较 SPT 生成候选能否省查询。实际计费含校准和查询。 | 只有总相关变化，没有对未见故障的误差或定位收益，停止。只在独立盒子里的极端输入有效，停止。第二个案例无法复现，保留 MFE 诊断结果，不升格为通用解释方法。 |
| **2　输入预算下的选组** | 预先登记可用传感器组、费用、测试切分和缺测策略。冻结模型支持掩码时走原生缺测路径，否则各组共用仅在开发集拟合的填补器。各方法排序后只评估少数预定预算点。若问题是从头少装传感器，可另设计同族小预测器重拟合，那是另一个决策任务。 | 主要看固定传感器数或费用下的留出误差，也报预定误差容限下所需传感器数。对照为组损失贪心和小规模穷举得到的最优可行误差、成对起步的 CMI、SURD/PIDF。预算相同时比较最终组合。 | 若收益来自填补器身份、利用留出标签搜组，或只有换掉预测器才出现，当前冻结解释证据不成立。最强直接基线已覆盖同一误差—费用曲线时停止。 |
| **3　紧凑层级的忠实性** | 复用四／八变量已知通道，再加入可区分重叠组、无交互、纯奇偶与强相关代理的负对照。另对一个冻结 MLP 用同样的读出和输入域查询。合成真值标注生成组。模型侧用对该函数独立查询所得的响应作为评估目标。要比较响应预测，给各组结果接同一类、同规模的读出，只在开发查询上拟合。 | 分开报精确组 PR-AUC/F1、重采样节点一致率与同样组数／读出自由度下的留出响应误差。对照 iShap、Archipelago、Faith-Shap 或 Shapley–Taylor、NID，以及同一 EI 表下的高阶归因或相关性树。满查询小任务用枚举核对数值。 | 不仅按两两边评分，否则高阶组误并时仍可能得高分。只恢复特意匹配的树、对重叠组稳定误并、或结构更稳定却不更忠实，都不支持独立课题。 |

**复用边界。** MFE 本地有冻结参考教师、EI 核对记录和逐轨迹结果。当前结果目录的逐轨迹误差只是汇总，不能反推出逐样本的组扰动响应。诊断报告另记了集群上的检查点和测试轨迹位置，本次只核对本地文件与报告。若做候选 1，优先用本地冻结教师和可用轨迹，仅补所需前向。既有报告已用过该批轨迹，若用其选择指标或故障，必须另留确认样本。MFE 是低维模拟系统，解释结论受固定教师、提前期、独立均匀输入盒和输出协议限制。整条输入轨迹的自然失效、现代多模态模型和真实传感器成本，需要独立案例验证。 [冻结教师和核对报告](../../experiments/spt_distillation/mfe_frozen_teacher_report.md) · [已完成的 MFE 诊断](../../experiments/spt_distillation/mfe_failure_diagnosis_report.md)

## 附录 C　方法边界与版本

- **独立干预和自然相关输入。** PEID 的源子集从同一独立干预诱导的联合分布取边缘。自然观察回答真实数据中哪些变量共同提供预测信息，条件填补回答在保持部分依赖时拿掉某组会怎样，两者和独立模型干预可能得到不同答案。若在同一相关分布上形式地计算同样的二分差，恒等式是 $I(\mathbf{X}_L;\mathbf{X}_R\mid\mathbf{Y})-I(\mathbf{X}_L;\mathbf{X}_R)$，它可为负。独立干预下的 Syn 非负性和 Queyranne 保证不能直接迁移。若每个子集各自改变输入分布，连这个共同分布的恒等式也不适用。相关分布结果应标为观测或条件分析，保留符号，另检查目标函数性质。 [当前主文 Methods](#zotero-版本核对) · [EID 方法契约](../method_contract.md)
- **分布外来自组合。** 单变量范围落在历史最小值和最大值内，拼起来仍可能偏离真实可达状态。MFE 的独立盒仅定义模型被问到的输入，冻结教师在自然测试的精度不能证明盒内联合响应可靠。应检查训练支持距离、物理可达性或仿真器一致性，分别报告自然轨迹、定义清楚的模型干预、离开支持的压力测试。可比较更窄的独立支持或独立分组，明确代价是改了问题、结果随干预改变。按相关条件采样的结果要另给语义，不用它替换标准 PEID 定义。
- **估计与查询成本。** SPT 每节点选使两子组内部 $\Xi$ 之和最大的二分，等价于使跨子组残余 Syn 最小。节点残余沿树相加闭合，高阶节点数值随所选路径而变。EID 0.3.0 在共同独立干预及相应对称次模条件下用 Queyranne，每节点 $O(m^3)$ 次代价查询，整树是递归贪心。估计值的非负性和超模性要分别核对。记录唯一输入前向数、子集 EI 数、密度拟合和墙钟。共享查询池可省前向，不能省略池的成本。连续 EI 优先用与数据相容的 TM，检查阶数、噪声或读出定义、密度拟合样本与估计不确定性。确定性连续响应可能使互信息奇异，跨方法须注册相同噪声或有限分辨率，并报告敏感性。估计 Syn 声明原生单位容差，保留原值和容差内负值计数，低于负容差时报最小值、阈值、数量并停止该分析。 [EID 方法契约](../method_contract.md) · [估计器说明](../estimators.md) · [Queyranne 原论文](https://doi.org/10.1007/BF01585863)
- **忠实性、交互对象和因果结论。** 数据真值组回答生成机制，冻结模型留出扰动回答模型依赖，单样本带符号归因回答某次预测的方向和幅度。Synergy 高低与非加性、预测损失和现实因果效应没有一一对应关系。尤其在连续任务上，任何特定 EI 噪声和输入域下的树都只是该模型的一种描述。要证明解释可行动，必须在未参与构树的轨迹、故障或环境中验证预先选出的组是否真的帮助完成决策。

### Zotero 版本核对

本次用原标题和“causal interactions”复查 Zotero。旧父条目 `P6UJCVG8` 已在回收站。可确认较新的本地主文为 *Revealing hierarchies of synergistic causal interactions in complex systems*，父条目 `4A3Q7YYM`、PDF `VY7ZYPAM`。PDF 创建于 10 月 27 日、修改于 10 月 29 日，10 月 30 日入库。另一父条目 `R68U4QXB` 的主文 `GRX5IJJQ` PDF 日期为 10 月 24 日，可用补充材料 `UTEBTIWV` PDF 日期为 10 月 25 日。两份材料未标明明确稿件版本，**较新主文与现有补充的同版关系未确认**。本报告沿用主文 Results 式（1）–（2）、Methods 式（5）、（7）、（10）–（12），及两份材料一致的共同干预、原始残余分裂与闭合定义。补充查读 S1.2、S3.2、S4.1–S4.2。工具箱 Queyranne 与补充 S4.2 的谱候选是不同的搜索实现。 [方法契约](../method_contract.md) · [来源清单](../source_manifest.json)

新版主文图 3 的 UniCM 结果也已覆盖一种可行动解释。作者用固定的模型干预计算目标与提前期特定的 $\Xi$-Shapley，再给独立岭回归校准器分配惩罚，冻结模型 nRMSE 从 1.253 降到 1.120。同强度均匀岭为 1.275，原先单独调参的均匀岭为 1.168，$\Xi$ 与 grouped SHAP 的差异区间包含零。补充材料记载 EI-Shapley 的差异区间也包含零。归因结果与 SPT 的选树相互独立。仅再做一次同类校准，不足以建立新的解释贡献。依据为主文 *Intervention-derived information for forecast improvement* 和现有补充 S10.1.2，二者同版关系如上。

### 检索边界与访问记录

聚焦 `partial information decomposition interpretability`、`SURD forecasting input selection`、`higher-order Shapley interaction hierarchy`、`knockoff interaction discovery`、`multimodal PID shortcut missingness` 与 `causal abstraction interchange intervention`。交叉核对正式出版页、arXiv/PMC 全文和作者实现。这是定向评估，覆盖范围不足以断言没有同题论文。Semantic Scholar 一次接口检索返回 429。NID 的 OpenReview PDF 遇到浏览器验证，改读作者 arXiv PDF。SURD 湍流正式全文入口不可用，正式记录用 DOI 核对，方法及数字取自对应的公开预印本 §2–4。Richter 等官网动态页查找受登录跳转影响，改查正式 PDF 与可读摘要。Fang 等的正式元数据与全文细节分别取自 PMLR 和 arXiv。Queyranne 原始 DOI 的出版社入口未能打开，工具箱的算法条件与复杂度根据当前方法契约和实现核对。复现入口仅核对可查性。
