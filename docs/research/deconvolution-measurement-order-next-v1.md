# 可选假设：生物混合发生在测量之前

研究问题是：从纯来源估计的“测得表达”，是否可以直接线性相加，来
解释实际混合后建库的RNA？CellBench确实先提取RNA、混合和稀释，再
建库测量。[作者实验设计](https://github.com/LuyiTian/sc_mixology/blob/master/cellbench.md)
相反，单细胞pseudobulk把已经测量的计数相加。若测量F非线性，
`F(sum RNA)`和`sum F(RNA)`就可能不同。这是可证伪假设，尚非失败原因诊断。

## 一个具体、可关闭的观测模型

假设测量前基因g、来源k的RNA为mu_gk，真实RNA质量份额theta位于simplex。
共同测量响应为`F_g(x)=A_g*x^beta`，beta>0。纯来源归一化测得表达为
`R_gk=A_g*mu_gk^beta/Z_k`。因此物理混合后的测量概率满足

`p_g(theta,eta,beta) ∝ [sum_k theta_k*(R_gk*exp(eta_k))^(1/beta)]^beta`，

其中eta吸收未知纯来源尺度，令最后一类eta为0固定共同尺度。A_g在这个
受限假设下消去。beta=1严格退化成带类型yield的普通线性混合。
这不是任意gene bias模型，也不是已验证的UMI碰撞方程。共享power、源
表达稳定和类型尺度可迁移都可能错误，必须逐项保留为可选设置。

一个关键识别事实：theta为任意纯类型时，任何beta和eta都给出同一R列。
所以无限多个相同纯表达来源，也不能识别beta。原任务已有已知1/3平衡
混合校准，可能打破这种不识别，但不是保证：若参考列相同则仍不能。
不靠任意参数硬边界制造识别，也不额外引入skewed训练组成。

定义`zeta_gk ∝ theta_k*(R_gk*exp eta_k)^(1/beta)`。未归一log-intensity
对eta_k的导数为zeta_gk，对beta为`-KL(zeta_g || theta)`。归一后减去p均值
即可得到proper multinomial score。将log(beta)的score在类型yield nuisance
score上投影，其剩余加权平方给出条件局部信息；这只在固定R和指定已知
混合下成立，不是全局唯一性、真实机制或置信区间。

这里用直接数值MLE和analytic gradient。不能把zeta直接当成真实转录本
的EM后验：一般beta下，p不再是原RNA线性混合似然。power mean和MLE
都是既有工具，候选贡献必须来自正确的研究问题、识别/校准理论及实际
解卷积提升，当前不作新算法或顶会创新性声明。

## 先做原校准检验

实现为独立[模型模块](../../src/emfm/models/measurement_order/README.md)、
[评估模块](../../src/emfm/evaluation/measurement_order/README.md)和
[Slurm入口](../../scripts/measurement_order/README.md)，配置见
[固定协议](../../configs/deconvolution-measurement-order-v1.json)。不改变旧代码。

使用原CellBench8fold、全部原genes、其他三种RNA量的纯来源。仅用原
mixture 1拟合，mixture 2只验证；cache完整加载校验，但evaluation行计数/
标签不参与统计、拟合和评分。此阶段没有query预测，也不增加校准标签。
重复fold共享wells，不能当独立生物重复。

对照必须包括：不校准线性、相同标签/似然的线性yield-MLE、power+yield
MLE，以及相同平衡anchor学习的普通gene bias预测。旧mean-share校准与
新全gene似然利用标签不同，故仅胜旧校准不能证明非线性机制。普通gene
bias控制只预测平衡anchor，不能因此宣称对新组成解卷积正确。

报告所有start、梯度驻点、局部信息、失效方向、等well和RNA加权评分。
若校准验证不支持，就不接入query主方法；若支持，也须下一独立阶段测
原四组完整query以及物理混合/测量后相加的适用边界，不能把source NLL
当比例精度。强FM应获得相同校准信息，所有准备和推断成本均需计入。

## 为什么暂不直接做UMI反演

scPipe包含基于UMI距离的去重与误差合并，其输出不能仅凭整数性质就
当成固定bin数下的原始占位计数。[scPipe原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6105007/)
需要核实本实验的barcode长度、去重键、历史参数及是否已有碰撞修正，
才可使用`Y~Binomial(B,1-exp(-lambda/B))`等特定观测模型。通用CEL-seq2
的6bp说明不能替代两个实际平台的处理证据。当前power模型不声称解决
该provenance缺口，生物机制与可发表创新仍有待证明。
