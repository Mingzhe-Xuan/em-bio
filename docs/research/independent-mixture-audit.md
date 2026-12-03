# 独立真实混合研究：GSE220605

这一来源用于检验CellBench结果是否跨研究成立，尚无独立预测结果。
原始公开表达文件、GEO SOFT和已发表Table S1已按原链接取得；
[来源清单](../../configs/gse220605-source-assets.json)保存URL、字节数及派生SHA。
三个源文件均未在本地作生物分析，通过SFTP发送原始源归档后才在Slurm审计。

[原论文](https://doi.org/10.1186/s13059-023-03016-6)提供六细胞系及六种
细胞数量混合组成、纯样本和混合样本的bulk技术重复，并另有流式与scRNA证据。
这与CellBench的RNA配比目标不同。表达单位、样本命名、比例表坐标和重复层级
须由审计恢复，不能直接把bulk矩阵当UMI，或把读数权重当细胞数比例。

原作者已比较OLS、DWLS及RNA数量校正SQUID；这些是必须面对的既有方法，
“校正RNA产率”本身不能作为新贡献。[原作者代码](https://github.com/favilaco/deconv_matching_bulk_scnRNA)
尚未完成固定版本复现。独立审计成功后，再冻结训练/验证/整组成留出、
校准预算、任务匹配FM及强统计基线，不依据外层结果挑条件。
## 已完成源审计

3027独立exit0，源码a7f600b，1.174秒。36个表达列逐一匹配GEO sample title，
36552个唯一原基因行，无非有限/负值，表达为整数；其中12809行直接匹配Ensembl格式，
其余身份仍待核对。18个纯样本和六种混合各三重复的样本轴已恢复。
原Table S1按原单元格恢复细胞计数、流式和scRNA三种比例。

GEO处理说明称RSEM1.30/Bowtie2定量，使用GRCh38/GENCODE v32/Ensembl98，
同条又写Assembly:hg19；保留这处源矛盾，不能静默修复。
文件说明为count values，整数性不能证明UMI或独立分子采样。
后续需要在基因身份/单位审计后选择read-count的工作似然和不确定性方法；
真实标签为细胞数配比，不直接等于RNA或read贡献。
