# BLEND-EMMAP：完整四任务结果与原单位配对分析

原预定生产者3964已完成全部34/34划分；独立Slurm3999核验每个父产物SHA、原输入/主方法身份，并重放四组宏分数后完成4/4配对分析。主方法M4、原面板、来源/校准/查询角色与真实标签预算保持。原默认mixSQP和本次EMMAP分别报告，没有按任务挑选求解器。

| 方法 | Kang | Baron | CellBench | GSE220605 |
|---|---:|---:|---:|---:|
| BLEND原生EMMAP＋原面板RNA读出 | 0.073093 | 0.025664 | 0.079280 | 0.027311 |
| 本文固定M4 | 0.037293 | 0.021210 | 0.079434 | 0.016163 |

M4在Kang、Baron、GSE220605的点误差较低，CellBench则略高。EMMAP的CellBench RMSE为0.0792796586，M4为0.0794336138，完整配对结果的差值约+0.000154；不声称在该任务上占优、等效或非劣。原BLEND默认mixSQP的四项结果仍保留，不能用较弱的默认行遮蔽这一设置。

原生gene filter和EMMAP拟合保持；过滤面板到原面板RNA的读出沿用类型内参考混合权重和来源保留RNA质量。该映射依赖来源表达谱与保留质量可迁移的假设，不是自动成立的生物学恒等式。完整单位与公式边界继续见[逐式核对](deconvolution-equation-comparison-v1.md)。

## 配对效应与固定预测敏感性

使用原评估单位、原seed和2000次簇权重改变，所有34划分及原库复用关系均保留。负差值表示M4误差较低。以下分位数只描述固定预测对原单位权重的敏感性，不是95%人口置信区间；参考、程序、校准和作者拟合均未重训。

| 数据 | ΔRMSE，M4−EMMAP | 固定预测权重敏感性2.5%–97.5%分位数 |
|---|---:|---|
| kang | -0.035800 | [-0.077975, +0.002985] |
| baron | -0.004455 | [-0.005933, -0.002223] |
| cellbench | +0.000154 | [-0.003134, +0.004667] |
| gse220605 | -0.011148 | [-0.017532, -0.005426] |

Baron和GSE220605的完整范围为负，原4供体与6配方的逐单位误差图也均较低，提供有限队列上的正向描述性证据。Kang和CellBench范围跨零；Kang宏差异明显受供体1039影响，CellBench的总体点差方向也不利于M4。全部单位与两种方向都保留，不能据宏平均宣称全面稳健胜出。

本次4项与原44项/35项完整比较最初合计为48项设置×数据比较、39项完整。3987现已完成，重复的四个EMMAP效应对象与3999逐值一致，只计一次；另新增[BayesPrism四项](deconvolution-bayesprism-results-v1.md)后当前为52项、43项完整。这些不是52个独立实验，也不把重复计算当作额外支持。全流程参考重拟合已补充两种BLEND：Kang在两种估计对象下均保持优势，Baron各有3/4排名反转，见[参考不确定性报告](deconvolution-reference-uncertainty-results-v1.md)。

## 证据与图

- 原生EMMAP：3964，源码b0e87658497951a06b1bcec94777d2cacda01048；完整manifest SHA8978b73d2ece24ce8e757a904f8d46996833bf4837bed5755811b01852c2274b。原统一输入3688，全部16/4/8/6合格。
- 独立只读审计/配对：3999，源码72642b2572d25a67ff028b5c4dba4ec1d56ce675；manifest SHA7da00254258b5a740256c370868a2df6fad64ea26e9ba0e5e95c0e6fd99f18be。使用[冻结配置](../../configs/deconvolution-paired-blend-emmap-v1.json)，沿用原统计和权重seed。
- 3964的5份小记录及3999全部18份文件均经SFTP临时文件SHA后采用；父生产者的全量产物由3999在Slurm核验。全部4张PNG已逐张视觉验收，SVG与逐样本/单位原值同时保留。

[Kang全部供体](../../results/native-task-records/20261209_blend_emmap/3999/paired_effects_kang.png)、[Baron全部供体](../../results/native-task-records/20261209_blend_emmap/3999/paired_effects_baron.png)、[CellBench原单位](../../results/native-task-records/20261209_blend_emmap/3999/paired_effects_cellbench.png)、[GSE全部配方](../../results/native-task-records/20261209_blend_emmap/3999/paired_effects_gse220605.png)。

本报告不把原控制器844次作者查询调用的历史总秒数作为公平效率。正式成本仍按原两首折、相同资源及完整冷/热重复测量另行汇总。
