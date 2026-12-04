# 外部临床数据线索：QuasarDeconData 源码核查

2026-12-05只核查源码与Git对象元数据，没有下载、解析该包的真实矩阵，也没有进行模型评估。固定版本为 `SergejRuff/QuasarDeconData@9f1bccb3537be6c801130f65ebc39988437fff13`。GitHub API首次请求429后未反复请求API；标准只读Git部分克隆固定了提交与树，只获取三个明确R源码blob，均重建Git blob SHA并记录长度和SHA256。源码证据在忽略的 `cache/quasar-source-audit/9f1bccb3537be6c801130f65ebc39988437fff13/`，数据文件没有检出。

这个包提供已处理临床RNA/流式数据，可能省去FASTQ重处理；但其“六列真值”和“六类参考”不能仅凭列名相同就视为生物学完全对应。[作者项目说明](https://github.com/SergejRuff/QuasarDeconData/tree/9f1bccb3537be6c801130f65ebc39988437fff13)。

固定URL的HEAD已返回200：GSE107011.rda为1,530,132B、GSE193141.rda为4,846,728B、pbmc_sc_ref.rds为33,533,440B；只检查响应元数据，没有获取文件体，不能将HEAD成功当作完整资源采用。三者Git blob分别为ea9e80e1eb63851af0061b0fb05ff01afb6dcef2、be851dfa6984baeb1381e61e1629e95988365c0a、1aa4bf80e872b028aad3a086c5effce81570f2b7。源码清单见[固定记录](../../configs/quasar-code-audit-v1.json)。

原生数据来源 [GSE107011](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE107011)包括4人分选免疫细胞参考和13人PBMC，公开处理文件为TPM。包文档中的Monaco对象则为12个bulk，不能把缺掉的一个样本、TPM单位或参考供体重合问题忽略。当前只是新的外部候选，尚未完成对象轴与单位验证。

其中GSE193141仍是此前已经审计的Morandini队列，属于新增处理来源，不是又一组独立生物学验证。

[固定R文档](https://github.com/SergejRuff/QuasarDeconData/blob/9f1bccb3537be6c801130f65ebc39988437fff13/R/data_documentation.R)对GSE193141明确说明：156个配对样本、39,376基因、NCBI基因ID；保留原8个重叠流式字段；五列B/CD4/CD8/NK/Monocyte直接采用原百分数，`Unknown`为 `1 - 五列之和`。它不是额外独立测得的细胞群，也不对父子门控作层级缩放。文档还说明15份保留样本的原RNA QC未通过。这些是作者文档的声明，尚未在本项目逐矩阵/原QC表复核；不能据此指控数据错误，也不能将总和1当作分母得到验证。

参考构造的[固定源码](https://github.com/SergejRuff/QuasarDeconData/blob/9f1bccb3537be6c801130f65ebc39988437fff13/data-raw/import_data_and_save_internal.R)在保存前明确排除标注为 `Dendritics` 的细胞，只保留counts和`celltype/donor_id`。`donor_id`在这个对象中表示pbmc6k/8k/10k来源标签，不等于已验证的三位独立受试者。由此不能断言该参考已经补齐我们此前缺少的树突细胞；参考中的`Unknown`也不能自动等同于流式算术余量。

bulk导入的[固定源码](https://github.com/SergejRuff/QuasarDeconData/blob/9f1bccb3537be6c801130f65ebc39988437fff13/data-raw/import_bulk.R)直接读取作者本地中间RDS再保存到包，未完整给出这些中间对象的原始GEO到比例转换链。数据可下载与加工过程可完全复现是两件事。未来需要将其对象值、原始流式/供体/QC、基因轴与发布资源逐一对照，再决定采用哪些明确目标。

可行的下一步是先做Slurm内无模型审计，并明确区分：五种可测细胞的绝对比例、覆盖类别内的条件比例、算术余量及缺失类别。新研究问题可以围绕如何利用不完整、重叠的实验监督而保持目标可解释展开，但仍须检查部分标签、门控约束与参考适配相关工作，不能预先宣称这是新方法或已有可靠临床胜负。
