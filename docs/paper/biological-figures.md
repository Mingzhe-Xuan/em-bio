# 生物学展示：现有图、论证顺序与缺口

2026-12-09。以下图均来自已验收的实际分析；原始表、完整失败、来源/状态/SHA记录在对应结果报告中。图文件保存在本地忽略目录，链接供当前工作区查看，不表示生成物已发布到普通Git。

要回答的生物学问题是：**参考中的哪些基因一起变化，这些程序有哪些功能，实际细胞内表达变化又会怎样影响组成估计？** 三个问题需要不同证据。功能富集不能代替表达变化，表达热图也不能代替组成误差验证。

## 图1：程序表达、功能与独立观测

建议三类面板并排；默认示例使用原案例顺序的首个 `101|ctrl`，不是按效果挑选最佳供体。全部案例留在附录。

| 面板 | 可直接查看的实际图 | 回答的问题 |
|---|---|---|
| A，来源分配相对RNA暴露 | [来源热图](../../results/native-task-records/20261208_program_evidence/3765/case0-log2_relative_allocation.pdf) | 同一程序在训练来源中有哪些相对变化？ |
| B，留出供体配对表达 | [control→IFN相对RNA响应](../../results/native-task-records/20261208_program_evidence/3765/case0-log2_relative_panel_response.pdf) | 从未进入训练的供体中，程序在不同细胞类型如何变化？ |
| C，Reactome/KEGG功能 | [普通ORA与表达/检出率匹配对照](../../results/native-task-records/20261208_reactome_kegg/3892/case0-enrichment.pdf) | 程序包含哪些功能注释，是否超过相同表达/检出结构的随机组？ |

可另附[查询拟合偏移](../../results/native-task-records/20261208_program_evidence/3765/case0-log2_amplitude.pdf)，但它是模型与组成联合估计的幅度，可能同时吸收技术偏移和参考误差，不能直接标作通路活性。

B图是类型内、面板内的相对表达，并非每细胞绝对RNA量。首例中P3只有5个基因，却出现最强色差；这提醒读者同时查看程序大小、原始计数及平滑影响。大色差不能直接解释为稳定通路响应。不同折的P0/P1不是天然对齐的生物程序，不跨折直接合并同一编号。

完整8位留出供体的配对图：[101](../../results/native-task-records/20261208_program_evidence/3765/case0-log2_relative_panel_response.pdf)、[1015](../../results/native-task-records/20261208_program_evidence/3765/case2-log2_relative_panel_response.pdf)、[1016](../../results/native-task-records/20261208_program_evidence/3765/case4-log2_relative_panel_response.pdf)、[1039](../../results/native-task-records/20261208_program_evidence/3765/case6-log2_relative_panel_response.pdf)、[107](../../results/native-task-records/20261208_program_evidence/3765/case8-log2_relative_panel_response.pdf)、[1244](../../results/native-task-records/20261208_program_evidence/3765/case10-log2_relative_panel_response.pdf)、[1256](../../results/native-task-records/20261208_program_evidence/3765/case12-log2_relative_panel_response.pdf)、[1488](../../results/native-task-records/20261208_program_evidence/3765/case14-log2_relative_panel_response.pdf)。

功能图已有20个原案例、21,008项联合分析检验；20/20案例有普通ORA命中，16/20有同时通过ORA和匹配阈值的命中。Kang的KEGG Ribosome再现计数为control 8/8、stimulated 7/8，Chemokine signaling为3/8、2/8；它们是功能描述，不是激活、因果或独立重复发现。四个无匹配命中的案例同样保留。现有图按普通ORA排序展示前12条，右侧匹配结果可能不强；不能因为左侧颜色亮就忽略右侧。[完整结果与背景规则](../research/deconvolution-reactome-kegg-results-v1.md)保留全部条目。

独立响应比较仅13/192项程序×类型×供体方向一致性达到匹配阈值，8项较小类型交互比较均未达到阈值；见[全供体一致性图](../../results/native-task-records/20261208_response_evidence/3779/response_coherence.pdf)和[交互残差图](../../results/native-task-records/20261208_response_evidence/3779/response_interaction.pdf)。因此不能把功能富集写成“各细胞类型共享同样的生物响应已得到验证”。

另已完成[GO BP/Reactome/KEGG三库分析](../research/deconvolution-go-reactome-kegg-results-v1.md)及[首例三库功能图](../../results/native-task-records/20261209_go_reactome_kegg/3934/case0-enrichment.pdf)：86,900检验，20/20普通命中、14/20匹配支持。三库与原两库是不同校正家族，不能合并择优；六个零匹配案例及全部20张新图保留。GO的翻译、免疫及IFN注释提供功能描述，仍不改变独立响应和组成误差结论。

## 图2：程序数是表达偏移容量，不是真实通路数

固定比较 (M=1,2,4,8,16)，保留主设置M4。已有四组完整图：[Kang](../../results/native-task-records/20261208_capacity_evidence/3771/capacity_evidence_kang.pdf)、[Baron](../../results/native-task-records/20261208_capacity_evidence/3771/capacity_evidence_baron.pdf)、[CellBench](../../results/native-task-records/20261208_capacity_evidence/3771/capacity_evidence_cellbench.pdf)、[GSE220605](../../results/native-task-records/20261208_capacity_evidence/3771/capacity_evidence_gse220605.pdf)。图同时报告误差、合格比例、来源分组稳定性、留出来源预测和成本，不能只画最优RMSE。

Kang/Baron/GSE的较低点误差分别位于M2/M4/M8；CellBench M8/M16只有5/8、4/8合格，不生成部分分数。Kang在M2之后的硬分组稳定性下降，说明更高容量不能直接解释成更多稳定生物通路。

五个新增同大小随机seed的四套对照图：[Kang](../../results/native-task-records/20261208_random_programs/3897/random-controls-kang.pdf)、[Baron](../../results/native-task-records/20261208_random_programs/3897/random-controls-baron.pdf)、[CellBench](../../results/native-task-records/20261208_random_programs/3897/random-controls-cellbench.pdf)、[GSE220605](../../results/native-task-records/20261208_random_programs/3897/random-controls-gse220605.pdf)。M4在三组上低于全部五个随机组，在CellBench高于全部五个。完整100设置见[随机对照报告](../research/deconvolution-random-program-results-v1.md)；不按数据集挑M或seed拼接主结果。

## 图3：固定真实组成，再改变表达状态

这是最接近中心生物学问题的验证。8位留出Kang供体的实际RNA份额固定，类型内表达变化从control逐渐移动到实测IFN响应；比较相同查询下的组成误差，同时画相对本方法零点的误差增量。

- [独立实测IFN响应](../../results/native-task-records/20261208_fixed_rna_mechanism/3782/heldout_paired.pdf)：主展示，不能由模型自己定义正确响应。
- [按表达变化大小匹配的打乱对照](../../results/native-task-records/20261208_fixed_rna_mechanism/3782/heldout_shuffled_matched.pdf)：区分响应结构与单纯扰动强度。
- [模型内共同幅度](../../results/native-task-records/20261208_fixed_rna_mechanism/3782/shared_program_control.pdf)：实现与数学正确性控制，生成方式有利于本模型。
- [类型特异响应](../../results/native-task-records/20261208_fixed_rna_mechanism/3782/type_specific_program_failure.pdf)、[程序内方向冲突](../../results/native-task-records/20261208_fixed_rna_mechanism/3782/within_program_conflict_failure.pdf)：保留模型失配和失败边界。

独立IFN单位强度下，M4的RMSE为0.196725，严格free为0.189245；相对各自零点的MSE增量也不支持前者更稳健。本文方法在此终点低于所测EMixed/DWLS/RNA-Sieve，但不能概括为“真实生物扰动下普遍更好”。[完整机制结果](../research/deconvolution-fixed-rna-mechanism-results-v1.md)保留800查询、4800方法记录、116个完整及4个缺失曲线点；技术seed不增加8位独立供体。

## 图4：测量支持与生物变异支持分开

已有[参考RNA深度：Kang](../../results/native-task-records/20261208_reference_robustness/3812/kang-reference_depth.pdf)、[Baron](../../results/native-task-records/20261208_reference_robustness/3812/baron-reference_depth.pdf)，以及[真实参考供体：Kang](../../results/native-task-records/20261208_reference_robustness/3812/kang-reference_units.pdf)、[Baron](../../results/native-task-records/20261208_reference_robustness/3812/baron-reference_units.pdf)。四张图覆盖42个完整方法点。

参考分子保留10%时，M4在两组上仍低于所测严格free/EMixed；仅剩两位Baron参考供体时，则略高于两者。减少RNA分子与减少独立供体并不等价，不能由前者推断普遍参考稀缺鲁棒性。[结果报告](../research/deconvolution-reference-robustness-results-v1.md)给出完整强度、实际供体数及归一化解释。

查询深度、随机缺基因和参考定义marker缺失现已完成[全部六项实际曲线](../research/deconvolution-measurement-robustness-results-v1.md)，原模型预算不变。缺基因后在生成/评分侧重算实际保留面板RNA真值，不沿用原分母。Kang/Baron查询分子保留10%时保持较低点误差；Baron严重缺marker时M4高于两个对照，Kang marker保留75%的M4只有75/80查询-seed记录合格。六张图同时显示完整误差与合格比例，不补失败点；不能据此声称普遍鲁棒。细胞抽样、技术任务的纯库减少和未知细胞类型仍是不同缺项。

## 当前可以怎样讲故事

可以陈述：**计数支持的程序给表达偏移提供了一种受限的统计表示；部分程序具有功能结构，在部分任务和压力条件下有助于定量，但程序稳定性、实际响应共享程度与参考供体支持决定其适用边界。**

还不能陈述：程序对应稳定真实通路、富集证明活性、共同响应已被普遍验证、所有扰动均更鲁棒，或生物图已经证明顶会级原创性。GO BP三库联合分析和测量曲线均已完成采用；技术程序解释及更强外部近邻仍待补，原负面结果保留。

## 参考供体不确定性图

[固定全部原查询的参考删除图](../../results/native-task-records/20261209_reference_uncertainty/3956/fixed-query-reference-effects.pdf)显示Kang的8/8和Baron的4/4种删除后，M4平均误差仍低于EMixed。[同时改变查询队列的完整删一图](../../results/native-task-records/20261209_reference_uncertainty/3956/whole-cohort-deletion-effects.pdf)保留Baron的3/4排名反转。两张图均全SHA/SFTP及Poppler/边界/逐张视觉验收，不作人口CI或独立重复解释；协议、全表和局限见[参考不确定性报告](../research/deconvolution-reference-uncertainty-results-v1.md)。

## 固定组成的实际刺激状态混合

[完整8供体状态响应曲线](../../results/native-task-records/20261209_completion_full/3963/heldout_state_mixture.pdf)同时显示绝对误差和相对自身零点的MSE增量；[虚假组成漂移](../../results/native-task-records/20261209_completion_full/3963/false-composition-drift.pdf)固定真实类型RNA份额，观察状态变化被误判成的组成变化。M4相对三个外部方法的正向结果与free/随机对照的反例同时保留。生成不使用程序，原8供体与全部5强度/5噪声seed均完整；2PDF全SHA、渲染及视觉验收。设计、全部数值及半合成边界见[机制专报](../research/deconvolution-state-mixture-results-v1.md)，不能替代真实外部干预或人口区间。
