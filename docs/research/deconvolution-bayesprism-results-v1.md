# BayesPrism：完整原面板RNA读出与四任务配对结果

原预定3810已完成全部34/34划分。独立Slurm3987核验原输入、主方法及两个强基线的每个父产物，重放全部宏分数，并完成8/8项固定预测配对。M4相对BayesPrism在Kang、Baron、GSE的点误差较低，在CellBench较高；GSE的权重敏感性范围跨零，不能写成稳定领先。

| 方法 | Kang | Baron | CellBench | GSE220605 |
|---|---:|---:|---:|---:|
| BayesPrism原生默认管线＋源保留RNA转移读出 | 0.054993 | 0.047624 | 0.071374 | 0.017332 |
| 本文固定M4 | 0.037293 | 0.021210 | 0.079434 | 0.016163 |
| 完整原划分数，BayesPrism | 16/16 | 4/4 | 8/8 | 6/6 |

主方法、原面板、来源/校准/查询角色及真实标签预算保持。Kang/Baron不增加混合比例标签；技术任务沿用原校准。没有从844次原作者查询调用中选择有利子集，也没有换用新benchmark。全部作者查询计数不是独立生物样本数。

## 原生输出与主表目标如何对齐

调用固定且未经修改的作者实现Danko-Lab/BayesPrism，版本19052052a6f30833b27e2148294459b0ba2f923e；作者默认基因过滤、参考更新及最终theta保留。参考是实际来源计数，技术纯RNA参考明确不解释为真实单细胞。拟合接口不接收评估比例；后续技术校准保持原任务角色。

原生流程默认移除部分bulk高表达outlier及来源零支持基因，因此最终theta首先对应其实际模型面板。原3735的过滤面板设置已完成全部34划分并保留，不能把这个目标直接冒充原完整面板RNA份额。本次3810为事先单列的可选完整面板读出，不按查询分数从两种设置择优。

对实际选中的基因集合S，按类型汇总原始来源计数，记录

\[
r_k=\frac{\sum_{i:t_i=k}\sum_{g\in S}X_{ig}}
          {\sum_{i:t_i=k}\sum_g X_{ig}},\qquad
\widehat q_k^{\rm full}
=\frac{\widehat\theta_k^{\rm final}/r_k}
       {\sum_\ell\widehat\theta_\ell^{\rm final}/r_\ell}.
\]

这里用原始计数按类型pool后的质量比，与原生collapse的约定一致；不是先把每个来源库归一化后求平均。该外推依赖“类型特异的来源保留RNA份额可迁移到查询”的假设。BayesPrism更新类型特异表达、参考平滑及过滤规则并不保证此假设；不能把外推称为无假设的单位恒等式。实际选中基因、原生theta、来源保留量及被删查询RNA量全部保留，详见[逐式审计](deconvolution-equation-comparison-v1.md)和[读出实现](../../src/emfm/evaluation/external_baselines/readouts.py)。

## 完整原单位配对与固定预测敏感性

使用原簇定义、原seed及2000次共同单位重加权；负差值表示M4误差较低。分位数仅描述固定预测对原单位权重的敏感性。来源、程序、作者表达更新及校准均不在重加权中重新拟合，**不是95%人口置信区间**。

| 数据 | ΔMSE，M4−BayesPrism | ΔRMSE | ΔRMSE的2.5%–97.5%权重敏感性分位数 |
|---|---:|---:|---|
| Kang | -0.00163344 | -0.017700 | [-0.025137, -0.008036] |
| Baron | -0.00181820 | -0.026414 | [-0.038946, -0.019027] |
| CellBench | +0.00121540 | +0.008059 | [+0.003221, +0.014566] |
| GSE220605 | -0.00003915 | -0.001169 | [-0.006712, +0.004519] |

Kang/Baron提供有限原单位权重范围内的正向描述性证据；CellBench相反，完整范围有利于BayesPrism。GSE点差约0.00117且范围跨零，部分配方方向相反。三项较低的点估计不意味着三个任务都稳定获胜，更不代表所有参考或新队列上的统计优势。

3987同时重复了已采用3999的四项BLEND-EMMAP分析；四个完整效应对象逐值一致，仅计一次。原28项加3969的16项、EMMAP的4项、本次新增BayesPrism的4项，当前共52项设置×数据比较，其中43项完整；这些不是52个独立实验。新参考删除的全流程分析目前覆盖EMixed及两种BLEND，不能由本次固定预测范围推广到BayesPrism。

## 采用证据、图与效率边界

- 3810源码c67d3abd2fb39e4aeca60ae896039c2df9d2644b，完成清单SHA cd5cc003d16e07f5c79840b360b8cd931418a74668f655b7b1728859cedd6e50，状态SHA ba480e388781f354081deadc31551856313274bd22d7e7ca2f309ff7c7a3cd1e。
- 3987源码b7c654e02f04b8dcdb58abb133a9d37e7cd4eee8，完成清单SHA 34a0d0ce1b5e0fc7800faeb222788b574fa8b0491be973ffaf7c621e685fdbc7，状态SHA 89a02305de2c39a7e485695be1e4b3b262393cb440653e410b346668ed871758。[固定后续协议](../../configs/deconvolution-paired-deferred-strong-v1.json)保留两种原生产者与完整父审计门禁。
- 本地采用results/native-task-records/20261209_bayesprism_full_rna下3810的5份小报告及3987的全部19份产物，共24份文件；服务器全量父产物由3987在Slurm验证，本地每份SFTP临时文件均经完整SHA后采用。四张实际PNG均逐张视觉检查，SVG、全部逐查询/单位误差、两种强基线的完整效应和冻结设置同时保留。

[Kang全部供体](../../results/native-task-records/20261209_bayesprism_full_rna/3987/paired_effects_kang.png)、[Baron全部供体](../../results/native-task-records/20261209_bayesprism_full_rna/3987/paired_effects_baron.png)、[CellBench原技术单位](../../results/native-task-records/20261209_bayesprism_full_rna/3987/paired_effects_cellbench.png)、[GSE全部配方](../../results/native-task-records/20261209_bayesprism_full_rna/3987/paired_effects_gse220605.png)。每张图同时显示BayesPrism与已有EMMAP，包含所有正反方向。

完整生产者的历史累计秒数不用于公平速度倍数。两种强近邻的原两首折、完整来源拟合与新查询重复成本正在独立协议中测量。原效率规划器3986在子任务提交前因临时空间预留低于公共接口下限而失败；旧记录保留，修复仅使用接口默认空间预留，以新身份恢复，不改变方法、原数据、诊断门禁或24块正式测量预算。提交或诊断时间不等于正式效率结果。
