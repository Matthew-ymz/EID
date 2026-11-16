# 实验二 · 八变量三层交互的开发检查

**两档容量均为提升空间不足。** 按方案完成 16 次普通 MLP 拟合，每次固定训练 20,000 步。较好的普通模型在 450 和 1,055 参数两档的平均教师 KL 都低于 0.001 nats，低于进入正式对照所需的 0.030 nats。即使把这两档的误差降到零，改善也达不到 0.010 nats。按停止规则，本轮在开发阶段结束，正式 SPT 性能比较与纯奇偶边界训练未启动。

| 普通 MLP 参数量 | 两隐藏层最终 KL | 六隐藏层最终 KL | 开发判定 |
|---:|---:|---:|---|
| 450 | <0.001 | <0.001 | 提升空间不足 |
| 1,055 | <0.001 | <0.001 | 提升空间不足 |

单位为 nats。每格展示该架构按 20,000 步平均 KL 选出学习率后的两个种子均值，按规定保留三位小数。各架构在两种学习率下也都低于 0.001 nats。无输入预测器的 KL 为 0.363 nats。图中点和误差线分别为两个初始化的均值与范围。学习曲线绘制同一批选出的配置，阴影同样覆盖两个初始化的范围。[主指标比较图](results/eight_variable_gate.png) · [学习曲线](results/eight_variable_learning.png)

结果说明，给定完整教师概率表和当前更新预算，普通 MLP 已能拟合该开发通道。开发通道只是八变量主通道的固定输入置换。这一步没有测量递归 SPT 的预测收益，也没有考察未查询组合上的泛化。

## 运行与方法复核

- 固定 256 种输入及 10% 的响应翻转噪声，开发通道输入置换为 `(8,3,6,1,7,4,2,5)`。无抽样硬标签。对两档参数量、两种深度和两档学习率运行所有组合，初始化种子为 900、901。同一深度和容量下比较学习率时，初始权重指纹一致。
- 主通道用本地 EID 0.3.0 精确求离散 EI 和 SPT。共评价 145 个切分，根分裂为 1234∣5678，总 $\Xi$ 为 0.363 nats。SPT 与三棵固定随机树均通过原始证据期望、信息闭合、原始及中心化概率重构检查。Syn 容差为 $10^{-10}$ nats，保留 8 个容差内的负残余，超出容差的负值为 0。纯奇偶通道也通过教师表与树证据的数值检查。100 步冒烟只核对实现与成本，未参与容量选择。
- 使用 6 个单线程本机 CPU 进程，开发阶段墙钟用时 46.6 秒，16 个更新循环的计时合计 210.5 秒。主通道选树和节点证据预计算分别用时约 0.18 和 0.02 秒。环境为 Python 3.11.8、PyTorch 2.14.1、NumPy 2.4.6、SciPy 1.17.1。
- 执行前重新检索 Zotero。原标题条目 `P6UJCVG8` 无附件；可用较新主文为 *Revealing hierarchies of synergistic causal interactions in complex systems*，`4A3Q7YYM / VY7ZYPAM`（PDF 修改于 2026-10-29），核对 Methods 式（5）、（7）、（10）–（12）；补充材料为 `R68U4QXB / UTEBTIWV`（2026-10-25），核对 S1.1、S3.2、S4.1。两份材料的同版关系未确认。本轮采用两者一致的共同干预、离散 EI 与原始残余分裂规则。

原始压缩 JSON 保存所有学习率及种子的损失曲线和固定报告点的逐状态概率。用保存的概率表独立重算了每次拟合的报告点 KL，并核对了全部 16 次的参数量和配对种子。[原始结果](results/eight_variable_development.json.gz)

从仓库根目录复跑开发检查和绘图。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/spt_distillation/eight_variable.py development \
  --workers 6 --output /tmp/spt-eight/development.json.gz
python experiments/spt_distillation/plot_eight_variable.py /tmp/spt-eight/development.json.gz
```
