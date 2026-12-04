# 真实血液数据：已公开的处理后矩阵与流式真值

2026年的omnideconv论文提供已处理的bulk count/TPM矩阵及流式比例，因而有比重做原始FASTQ更快的外部验证路径。当前只完成资源取得，尚未运行生物学轴/供体拆分或模型比较。[论文数据说明](https://link.springer.com/article/10.1186/s13059-026-03955-w)、[deconvData项目](https://figshare.com/projects/deconvData/197794)。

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

服务器3227的direct获取首次TCP超时。随后原8资源12.69MB已通过SFTP逐前缀/窗口ACK与全SHA全部采用，尚未进行真实RDS/轴/门控审计；接下来Slurm复验已落盘资源并与原始元数据做严格字面ID join。不存在完整对应关系、供体重复未分组或类别/分母未核实的情况均不进入模型评价。
