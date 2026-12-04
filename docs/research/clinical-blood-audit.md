# 真实血液数据：已公开的处理后矩阵与流式真值

2026年的omnideconv论文提供已处理的bulk count/TPM矩阵及流式比例，因而有比重做原始FASTQ更快的外部验证路径。已完成首轮Slurm对象、轴和供体审计，尚未运行模型比较。[论文数据说明](https://link.springer.com/article/10.1186/s13059-026-03955-w)、[deconvData项目](https://figshare.com/projects/deconvData/197794)。

固定Figshare `Validation_real`文章25347757版本4，元数据更新于2026-11-29。已取得8个原资源共12,690,208字节，每个通过发布MD5、长度和独立SHA256；[清单](../../configs/clinical-blood-source-v1.json)保留不可变file ID和下载URL。未在本地解析真实矩阵或拟合参数。

| 资源 | 用途 | 当前边界 |
| --- | --- | --- |
| Morandini counts / FACS，GSE193142 | 真实健康血液外部验证候选 | 159唯一供体已原ID验证，仅156有FACS；父子门控、原QC及目标定义待核 |
| Linsley purified counts / cell type，GSE60424 | 独立研究的纯来源参考候选 | 114个分选样本与6类标签精确配对；含疾病/治疗，供体与类别覆盖尚须控制 |
| Hoek counts / FACS，GSE64655 | 重复时间点端到端外部检查 | 8份来自2位供体各4时间点；5类比例和小于1，不能当8个独立样本 |
| Finotello counts / FACS，GSE107572 | 小规模外部验证 | 9个RNA与12个FACS按ID精确交集9个；保留Other和缺失来源，不静默归一化 |

Altman的`counts.rds`与`TPM.rds`在发布元数据中具有相同长度14,435,079和相同MD5 `6c28bace29371c9ca1cc3b498b7d1d82`。在单位核实前不认证其为raw counts；这是输入完整性问题，发生在查看任何方法表现之前。元数据的许可字段为空，如实保留，当前不把数据文件加入Git。

后续先在Slurm用base R/CSV检查原对象类型、样本/基因/类别轴、数值范围及原供体标识，确认参考覆盖和目标分母。预先固定按供体外层拆分及内层选模；EMixed、计数模型、原表达和FM获得相同参考与真实标注预算。只有来源与角色验证完成才冻结正式benchmark；资源下载不等于临床效度成立。该RNA-only路径补充原多组学计划，不虚构配对DNAm，也不取代尚未完成的HADACA3审计。

## 原始供体与门控来源

原始ATAC-clock论文确认队列为159名20–74岁健康供体，同时获得RNA、ATAC和流式测量；这不代表发布的每个组学子集都通过相同QC。[原始研究](https://doi.org/10.1007/s11357-023-00986-0)。源代码固定`SunScript0/ATAC-clock@1b1b73881a435baeade20606823f26ef9e4a0f08`，原meta.tsv30986B和三个处理脚本已验证Git blob与SHA。[原元数据清单](../../configs/morandini-original-source-v1.json)保留Subject/GSM_rna/SRR_rna等身份及8个flow字段的来源。尚未以此在本地计算真实样本配对。

流式字段同时含Monocytes、Granulocytes、Lymphocytes和T/B/NK、CD4/CD8，包含父子门控。已有EPIC-ATAC研究对该队列逐层缩放，再得到总和为1的比例；这不能单独证明原始各字段使用不同分母，也可能涉及未覆盖子类和测量不一致，仍须核对门控图和来源。父类与子类不能直接拼成独立叶类别。[已发布处理说明](https://elifesciences.org/reviewed-preprints/94833)。审计只报告原量和父子总量，不进行自动校正或把总和1视为生物学分母验证。

服务器3227的direct获取首次TCP超时。随后原8资源12.69MB通过SFTP逐前缀、窗口ACK与全SHA全部采用；3231在私有RAM目录完成全部资源及原metadata审计，exit0，2026-12-04T15:35:47Z至15:35:49Z。记录已通过SFTP和所有artifact SHA取回，位于忽略的`results/native-task-records/20261204_clinical_v2`。这只是数据审计成功，不是模型效果。

实际Morandini为39,374基因×159 RNA样本，原GSM_rna逐一映射159唯一Subject；年龄20–74，女42/男117。FACS仅156份；缺失GSM6102377、GSM6102382、GSM6102408，不填补或当作零。8列同时有父类/子类，列总量1.5239–2.43941，不能放在同一simplex中。参考计数为20,558基因×114分选样本，标签是显式`sample/pure_cell_type`两列表，原vector-only读取器未支持；补支持后须重新Slurm复验类别与配对。

Hoek的8个RNA/FACS ID精确匹配，但ID为HD30/HD31各四个时间点，需原来源核实供体后分组，不能作为8位独立供体。其已测5类总量0.9121–0.9523，不静默强制归一化。Finotello有9个RNA、12个FACS，按ID精确交集为9个；不能按位置截取前9列。缺RNA的pbmc_3、pbmc_8、pbmc_11保持在审计记录。三个队列与分选参考精确共享基因分别20,558、9,691、9,691，均为符号，尚未准备原生FM基因ID输入。

2026 omnideconv论文方法报告统一STAR/Salmon处理为read counts/TPM，因此整数矩阵不等于UMI观测。其正文Morandini评估样本数与方法/本次v4资源不同，必须注明我们固定的版本和实际156配对范围，不能把论文评估样本数或性能直接移植过来。该论文也已研究RNA产率、缺失来源、细粒度标签和跨参考偏差，这些本身不能作为新贡献。Linsley在原文中用于纯样本spillover验证；我们若将其用作独立分选参考，属于不同评估协议，需要明确参考角色、细胞覆盖和全模型公平性。[处理与评估方法](https://link.springer.com/article/10.1186/s13059-026-03955-w)。

Slurm3232已复验完整8资源和原meta（c44a385，exit0，15:50:12–15:50:15Z）。标签表严格按sample字段与114个RNA ID一一对应：B20、Monocytes20、NK14、Neutrophils20、CD4 T20、CD8 T20。v3 SFTP ZIP345169B，SHA`4005e8b859dcbf0d9b2b1d1a303c9289ee3699a17108330ee5c3c8a5afe02a26`，29记录逐成员size/SHA通过；全部轴和原标签保存在忽略的`results/native-task-records/20261204_clinical_v3/`。缺少mDC、Tregs及未分类细胞；Neutrophils与Granulocytes不是可无证等同的类别。ID配对通过不等于细胞类别或真值分母认证。

原[GSE64655设计](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE64655)已确认Hoek为2位供体、疫苗前及后1/3/7天，必须按HD30/HD31整体分组。原[GSE60424设计](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60424)说明Linsley参考包含健康者及T1D、ALS、脓毒症、MS治疗前后；不能把114个纯样本当作114位健康供体，也不能默认全体参考与健康Morandini背景一致。后续需要显式供体/疾病/处理metadata和按供体构造伪混合，比较参考变化时所有方法使用相同参考。不能看性能后再选择健康参考或删困难类别。

这些血液队列及六来源混合已经出现在[DECONVersation的FM benchmark](https://github.com/nygenome/DECONVersation)中，不能把增加这些数据本身称为创新。固定`a777bf2dc75b21d7a34b4ce38512ba355959cf53`的公开Hoek教程使用Hao单细胞参考，并把pDC/mDC合并后与原FACS对齐；这与本次候选Linsley分选参考不是同一协议。不能拿其发表分数直接当作我们相同信息预算的结果。

目标分母也会产生方法无法突破的误差下限：若K个观测标签之和为s，而预测强制总和为1，由Cauchy–Schwarz有`RMSE >= |1-s|/K`。例如Hoek五类标签和0.9121–0.9523，单样本该下限约0.00954–0.01758。它只是基本约束推导，不是新定理，也不说明这些标签错误；它说明需要区分绝对比例、已覆盖类别内条件比例与未观测余类，不能通过静默归一化改变生物学问题。
