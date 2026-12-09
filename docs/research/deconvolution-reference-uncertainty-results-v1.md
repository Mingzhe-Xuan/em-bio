# 参考供体不确定性：完整重拟合与固定查询分析

**已获得一项范围明确的正向结果：保持原查询及其权重不变时，Kang的8种、Baron的4种参考身份删除后，M4的宏RMSE均低于原生EMixed。** 同时删除该供体的查询时，Baron有3/4种排名反转；这项不利结果并列保留。两种分析回答不同问题，不能挑选其中一种充当普遍稳定性或人口显著性的证明。

Slurm3936/3937先完整复现原20个查询条件的参考、程序划分、预测及主表分数，再完成124个查询条件的参考/程序/签名重拟合。全部12种队列删一均合格，未删除失败或修改原预算。3956只读汇总两种估计对象；30份采用文件经源/状态/全产物SHA和SFTP核验，两张PDF均经Poppler渲染、页边界及逐张视觉检查。主方法、主表和旧bootstrap结果保持。

## 为什么需要区分两种删除

参考供体既决定来源谱和程序，又可能参与其他外层查询的评估。仅重加权已有预测没有传播参考变化；把重叠外层折或重复条件当作独立样本也没有解决这一问题。

第一种分析从整个队列删除供体\(d\)及其全部条件，在其余每个查询中同时删除该供体的参考，重新估计参考、程序及EMixed签名。Kang剩7位查询供体、每个查询6位训练参考；Baron剩3位查询供体、每个查询2位训练参考。原面板、类型轴、平滑、M4和收敛预算固定。两条件先在各自供体内平均，再对供体等权汇总MSE并开方。

第二种分析保留**全部原始查询、真值和权重**，只从参考池移除身份\(d\)。其他供体查询复用上述真实重拟合；供体\(d\)自身的查询原本已经整位排除身份\(d\)，因此精确复用其原锚点。该复用不复用别人的预测，也不以原参数替代需要重新拟合的参考。若\(e_{m,i}^{(-d)}\)为供体内平均的类型MSE，则

\[
R_{m,\mathrm{ref}}^{(-d)}=
\frac{e_{m,d}^{\mathrm{original}}+\sum_{i\ne d}e_{m,i}^{(-d)}}{n},
\quad
R_{m,\mathrm{cohort}}^{(-d)}=
\frac{\sum_{i\ne d}e_{m,i}^{(-d)}}{n-1}.
\]

固定查询分析在队列删一结果可见后补充制定，明确是事后分析；两套完整结果同时报告。它隔离了参考变化，第一种则同时改变参考和查询人群。

## 固定原查询：两组生物数据的正向结果

下表均为\(\Delta=\mathrm{M4}-\mathrm{EMixed}\)，负值表示M4误差更低。范围是枚举所有原参考身份删除的最小/最大值，**不是95%置信区间**。

| 数据 | 固定查询条件 | 原宏RMSE，M4 / EMixed | 完整参考删除数 | ΔMSE范围 | ΔRMSE范围 |
|---|---:|---|---:|---|---|
| Kang | 16，8供体 | 0.037293 / 0.061662 | 8/8 | [-0.00638224, -0.00149538] | [-0.050586, -0.013483] |
| Baron | 4，4供体 | 0.021210 / 0.029246 | 4/4 | [-0.00030071, -0.00003105] | [-0.005095, -0.000481] |

因此，相对EMixed的Kang/Baron点误差优势没有因删除任意一位可用参考身份而消失。Baron最小剩余优势仅约0.00048，较原始差距明显缩小；不能描述为“所有参考变动下均大幅领先”。这也不意味着每个细胞类型、每个查询或每种误差指标均更稳定。

完整固定查询图：[PDF](../../results/native-task-records/20261209_reference_uncertainty/3956/fixed-query-reference-effects.pdf)、[SVG](../../results/native-task-records/20261209_reference_uncertainty/3956/fixed-query-reference-effects.svg)。每个点是一种参考身份删除；虚线为原完整队列差值，所有点及所有原供体均显示。

## 同时改变查询队列：Baron的优势并不稳定

| 数据 | 删除供体 | M4 RMSE | EMixed RMSE | ΔRMSE |
|---|---|---:|---:|---:|
| Kang | 101 | 0.041555 | 0.059062 | -0.017507 |
| Kang | 1015 | 0.038871 | 0.078581 | -0.039710 |
| Kang | 1016 | 0.031084 | 0.087719 | -0.056635 |
| Kang | 1039 | 0.034399 | 0.043255 | -0.008856 |
| Kang | 107 | 0.039000 | 0.067909 | -0.028909 |
| Kang | 1244 | 0.037606 | 0.073165 | -0.035558 |
| Kang | 1256 | 0.037882 | 0.078268 | -0.040386 |
| Kang | 1488 | 0.051309 | 0.066058 | -0.014749 |
| Baron | human1 | 0.030634 | 0.035407 | -0.004773 |
| Baron | human2 | 0.036973 | 0.036851 | +0.000123 |
| Baron | human3 | 0.027196 | 0.025362 | +0.001835 |
| Baron | human4 | 0.029193 | 0.027850 | +0.001343 |

Kang的完整队列删一仍为8/8负差值，ΔMSE范围[-0.00672845,-0.00068768]。Baron仅1/4为负，ΔMSE范围[-0.00031523,+0.00009643]。后者说明当前少量供体上的平均优势依赖查询人群；固定查询下参考删除的优势不能外推到任意新队列。

完整队列删一图：[PDF](../../results/native-task-records/20261209_reference_uncertainty/3956/whole-cohort-deletion-effects.pdf)、[SVG](../../results/native-task-records/20261209_reference_uncertainty/3956/whole-cohort-deletion-effects.svg)。没有将Baron的三个反向点隐藏在补充材料或成功子集之外。

逐查询预测L1漂移也保留。Kang的M4/EMixed最大漂移为0.518149/1.177014；Baron则为0.154816/0.095307，M4的最大漂移反而更大。这是原查询条件×参考删除的描述性范围，不是独立抽样分布，也不能由Kang最大值较小推断每个查询都更可靠。

## 能写入论文的结论及剩余缺口

可以写成“在原Kang和Baron查询集合上，删除任意单个参考身份并重新学习程序后，相对EMixed的平均组成误差优势保持；小供体队列的查询人群变化仍可改变排名”。这比固定拟合的重加权敏感性多传播了参考构建、硬程序选择和下游拟合的不确定性，但仍只条件于原面板、开发选择、已观察供体和这一类有限参考扰动。

相互重叠的删一队列、Kang两个条件和124个重拟合不是124个独立生物重复。当前不计算相应的独立符号检验、人口p值、普通jackknife标准误或名义95%覆盖率。旧[200次整供体bootstrap](deconvolution-donor-bootstrap-results-v1.md)中的支持不足及拟合失败保持，不能被本次全合格设计“替换修好”。硬分组和模型比较还涉及相对稳定性条件，见[新增协议与方法学来源](deconvolution-completion-evidence-v1.md)。

相同参考删除网格现已补入BLEND默认和EMMAP，结果见下节；其余统计近邻及FM仍未覆盖这项全流程分析，不能声称已对全部外部方法获得统计优势。CellBench/GSE的独立技术制备层级及可适用区间仍按[原单位审计](deconvolution-baselines-and-uncertainty-v1.md)处理。[20管线正式效率](deconvolution-efficiency-results-v1.md)已完成，复用M4结果的本次参考扩展不用于端到端效率比较。

## 强统计近邻：Kang的优势保持，Baron的排名会改变

4013/4014在原8/4供体、原16/4查询条件及相同参考删除上下文中，补入两种原生BLEND设置，不按数据集选择求解器。先重放3965/3964的完整来源预测，再执行全部288次原生调用。3936/3937已完成的144个M4上下文只在原始参考、pooled签名、身份排除及硬程序/预测逐项一致后复用，没有以旧完整参考预测替代需要重拟合的删除结果。原主方法、面板、种子、RNA读出假设和参数预算均保持。

4015已核验两个生产者的全部产物及源/状态身份，重新从全部60行锚点与372行删除方法记录计算预测MSE、原宏分数、两种估计对象和完整范围；没有成功子集或新p值。下表负值仍表示M4较低，范围仍是有限参考敏感性，**不是人口置信区间**。

| 对照 | 数据 | 估计对象 | 完整删除数 | ΔMSE范围，M4−对照 | ΔRMSE范围，M4−对照 |
|---|---|---|---:|---|---|
| BLEND默认 | Kang | 固定原查询，仅删除参考 | 8/8 | [-0.00600098, -0.00280216] | [-0.048427, -0.023226] |
| BLEND默认 | Kang | 同时删除查询供体 | 8/8 | [-0.00687091, -0.00042372] | [-0.052607, -0.005689] |
| BLEND默认 | Baron | 固定原查询，仅删除参考 | 4/4 | [-0.00005770, +0.00004777] | [-0.001050, +0.000754] |
| BLEND默认 | Baron | 同时删除查询供体 | 4/4 | [-0.00004766, +0.00017186] | [-0.000768, +0.003109] |
| BLEND-EMMAP | Kang | 固定原查询，仅删除参考 | 8/8 | [-0.00604612, -0.00279978] | [-0.048689, -0.023210] |
| BLEND-EMMAP | Kang | 同时删除查询供体 | 8/8 | [-0.00694037, -0.00040693] | [-0.052986, -0.005479] |
| BLEND-EMMAP | Baron | 固定原查询，仅删除参考 | 4/4 | [-0.00005303, +0.00004739] | [-0.000966, +0.000748] |
| BLEND-EMMAP | Baron | 同时删除查询供体 | 4/4 | [-0.00004660, +0.00017315] | [-0.000751, +0.003134] |

**Kang的正向结论现在同时覆盖两种强近邻及两种估计对象：每一种原供体删除后，M4的宏组成误差均较低。** 固定查询时最小剩余RMSE优势约0.02321；同时改变查询队列时约0.00548。删除1039时后者的优势明显缩小，这个最不利点同样显示在图中。重叠删除不能当成8个独立成功重复或转成独立符号检验。

Baron中，两种BLEND、两种估计对象均在删除human2、human3、human4时发生排名反转，仅删除human1时M4仍较低。因此，先前相对EMixed的固定查询正向结果不能推广为“Baron对强近邻也稳定领先”。完整来源的M4点误差较低，与参考减少后的排序不稳定可以同时成立；当前结果不能确定其生物或数值原因。

两张图各含Kang/Baron×两种估计对象的全部点及原完整来源差值，没有只画有利面板：[BLEND默认PDF](../../results/native-task-records/20261209_strong_reference_uncertainty/4015/blend-default-full-rna-reference-effects.pdf)、[SVG](../../results/native-task-records/20261209_strong_reference_uncertainty/4015/blend-default-full-rna-reference-effects.svg)；[BLEND-EMMAP PDF](../../results/native-task-records/20261209_strong_reference_uncertainty/4015/blend-emmap-full-rna-reference-effects.pdf)、[SVG](../../results/native-task-records/20261209_strong_reference_uncertainty/4015/blend-emmap-full-rna-reference-effects.svg)。全部38份采用文件经全SHA/SFTP核验，两张实际PDF通过Poppler渲染、页边界及逐张视觉检查。

## 复现与产物

强近邻拟合源码35be87fbc56e54609ef90f43148673fc6b1e5eca，4013/4014；只读全网格汇总源码1e94b611bb27a1565aabec69344abe9e7cae31e1，4015。[可选计划](../../configs/deconvolution-reference-uncertainty-strong-blend-v1.json)、[实际生产者清单](../../configs/deconvolution-reference-uncertainty-strong-blend-producers-v1.json)及[汇总入口](../../scripts/reference_uncertainty/collect_strong_blend.py)保留原设计与资格门禁。本地采用目录为results/native-task-records/20261209_strong_reference_uncertainty下4013/4014/4015，分别14/14/10份文件；complete-artifact-adoption.json记录全摘要。三份完成清单SHA依次为6824b19fb42e97fb28bee14896905a5971a72b351f9b3049d3503e9e7d51b4d6、59d287ea61cbeabf1002d7b159814626b138d7b58e7cebeee6c1f709b623f82d、e1616ed27645a5e753a37bc9141b8ee8126fc3f198553b1fb066244f2a79eac7；状态SHA依次为02f961ab0bf6dcff994f3025364b853a25f04ff1d0f03b6f633bfb612e0586e5、e79215f6f88149233941c151e0005ba8989be07ed4acdc4579ea1d1a199292c4、674532cf0be860c57d5095a96420f43e04e7adb316f84b54380a7b513d3b0ab1。生成物继续不进入普通Git。

- [完整重拟合模块](../../src/emfm/evaluation/reference_uncertainty/README.md)、[运行与汇总入口](../../scripts/reference_uncertainty/README.md)、[实际生产者固定清单](../../configs/deconvolution-reference-uncertainty-producers-v1.json)。
- 拟合源码 `6ce374444710612e1615faa51e297f8a300d29d2`，Slurm3936/3937；两估计对象汇总源码 `1c765744d26269ba662925460abcb93b08b99401`，Slurm3956。旧3955队列删一图保留，不用于选择更有利结果。
- 本地采用：`results/native-task-records/20261209_reference_uncertainty/{3936,3937,3956}`。3936/3937各10份、3956共10份文件，`adoption.json`记录源路径、大小及SHA；全部拟合轨迹和参考哈希由原生产者在服务器保留，不进入普通Git。
- `query-scores.tsv`、`anchor-query-scores.tsv`保留每查询条件×方法的原MSE、预测、真值及资格；`prediction-drift.tsv`保留全部漂移；3956的两份效应表与`summary.json`保留两种完整网格及范围。
