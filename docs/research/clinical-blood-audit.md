# 真实血液数据：已公开的处理后矩阵与流式真值

2026年的omnideconv论文提供已处理的bulk count/TPM矩阵及流式比例，因而有比重做原始FASTQ更快的外部验证路径。已完成首轮Slurm对象、轴和供体审计，尚未运行模型比较。[论文数据说明](https://link.springer.com/article/10.1186/s13059-026-03955-w)、[deconvData项目](https://figshare.com/projects/deconvData/197794)。

固定Figshare `Validation_real`文章25347757版本4，元数据更新于2026-11-29。已取得8个原资源共12,690,208字节，每个通过发布MD5、长度和独立SHA256；[清单](../../configs/clinical-blood-source-v1.json)保留不可变file ID和下载URL。未在本地解析真实矩阵或拟合参数。

| 资源 | 用途 | 当前边界 |
| --- | --- | --- |
| Morandini counts / FACS，GSE193142 | 更大规模的真实血液样本外部验证候选 | 论文报告159个bulk样本；还需核对重复供体/时间点、类别、计数单位，不能直接叫159个独立患者 |
| Linsley purified counts / cell type，GSE60424 | 独立研究的纯来源参考候选 | 论文报告114个分选样本；与bulk的共同基因、类别覆盖和供体隔离待验 |
| Hoek counts / FACS，GSE64655 | 8个bulk样本的小规模端到端外部检查 | 已取得CSV字节；原始类别与分母仍须Slurm核验 |
| Finotello counts / FACS，GSE107572 | 9个bulk样本的外部验证 | 不能将缺失来源强制设零或静默重归一化真值 |

Altman的`counts.rds`与`TPM.rds`在发布元数据中具有相同长度14,435,079和相同MD5 `6c28bace29371c9ca1cc3b498b7d1d82`。在单位核实前不认证其为raw counts；这是输入完整性问题，发生在查看任何方法表现之前。元数据的许可字段为空，如实保留，当前不把数据文件加入Git。

后续先在Slurm用base R/CSV检查原对象类型、样本/基因/类别轴、数值范围及原供体标识，确认参考覆盖和目标分母。预先固定按供体外层拆分及内层选模；EMixed、计数模型、原表达和FM获得相同参考与真实标注预算。只有来源与角色验证完成才冻结正式benchmark；资源下载不等于临床效度成立。该RNA-only路径补充原多组学计划，不虚构配对DNAm，也不取代尚未完成的HADACA3审计。

## 原始供体与门控来源

原始ATAC-clock论文确认队列为159名20–74岁健康供体，同时获得RNA、ATAC和流式测量；这不代表发布的每个组学子集都通过相同QC。[原始研究](https://doi.org/10.1007/s11357-023-00986-0)。源代码固定`SunScript0/ATAC-clock@1b1b73881a435baeade20606823f26ef9e4a0f08`，原meta.tsv30986B和三个处理脚本已验证Git blob与SHA。[原元数据清单](../../configs/morandini-original-source-v1.json)保留Subject/GSM_rna/SRR_rna等身份及8个flow字段的来源。尚未以此在本地计算真实样本配对。

流式字段同时含Monocytes、Granulocytes、Lymphocytes和T/B/NK、CD4/CD8，包含父子门控。已有EPIC-ATAC研究明确对该队列逐层缩放再得到总和为1的比例，因此不能把不同分母的原始百分数直接拼成独立叶类别。[已发布处理说明](https://elifesciences.org/reviewed-preprints/94833)。本轮新入口只报告原量和父子总量，不进行自动校正或把总和1视为生物学分母验证。

服务器3227的direct获取首次TCP超时。随后原8资源12.69MB通过SFTP逐前缀、窗口ACK与全SHA全部采用；3231在私有RAM目录完成全部资源及原metadata审计，exit0，2026-12-04T15:35:47Z至15:35:49Z。记录已通过SFTP和所有artifact SHA取回，位于忽略的`results/native-task-records/20261204_clinical_v2`。这只是数据审计成功，不是模型效果。

实际Morandini为39,374基因×159 RNA样本，原GSM_rna逐一映射159唯一Subject；年龄20–74，女42/男117。FACS仅156份；缺失GSM6102377、GSM6102382、GSM6102408，不填补或当作零。8列同时有父类/子类，列总量1.5239–2.43941，不能放在同一simplex中。参考计数为20,558基因×114分选样本，标签是显式`sample/pure_cell_type`两列表，原vector-only读取器未支持；补支持后须重新Slurm复验类别与配对。

Hoek的8个RNA/FACS ID精确匹配，但ID为HD30/HD31各四个时间点，需原来源核实供体后分组，不能作为8位独立供体。其已测5类总量0.9121–0.9523，不静默强制归一化。Finotello有9个RNA、12个FACS，按ID精确交集为9个；不能按位置截取前9列。缺RNA的pbmc_3、pbmc_8、pbmc_11保持在审计记录。三个队列与分选参考精确共享基因分别20,558、9,691、9,691，均为符号，尚未准备原生FM基因ID输入。

2026 omnideconv论文方法报告统一STAR/Salmon处理为read counts/TPM，因此整数矩阵不等于UMI观测。其正文Morandini评估样本数与方法/本次v4资源不同，必须注明我们固定的版本和实际156配对范围，不能把论文评估样本数或性能直接移植过来。该论文也已研究RNA产率、缺失来源、细粒度标签和跨参考偏差，这些本身不能作为新贡献。Linsley在原文中用于纯样本spillover验证；我们若将其用作独立分选参考，属于不同评估协议，需要明确参考角色、细胞覆盖和全模型公平性。[处理与评估方法](https://link.springer.com/article/10.1186/s13059-026-03955-w)。
