# 原程序的 GO BP / Reactome / KEGG 联合功能分析

2026-12-09实际完成。3933在原20个生物案例上重放参考/查询后计算三数据库联合富集；3934只读汇总并排版。全部父子产物SHA、原表达表逐字节一致性及30份选定文件的SFTP完整SHA核验通过。20张新功能PDF均经Poppler渲染、严格文字页边界和逐张视觉检查，超页文字数为零。原程序、预测、主方法及5.1数值不变。

## 注释、背景与校正家族

[固定联合清单](../../configs/program-human-go-reactome-kegg-snapshot-v1.json)保留实际版本匹配构建的13,799个非空GO BP条目、原2,874个Reactome条目及Enrichr的320个KEGG_2021_Human条目。GO的GAF/ontology版本、原始SHA、NOT过滤、证据代码和仅沿`is_a`/`part_of`传播的审计见[准备结果](deconvolution-go-preparation-results-v1.md)。注释不用于训练、分组、选M或比例预测。

每折/数据库的背景仍为原面板内、实际来源计数支持、symbol唯一且可注释的基因，测试该背景内10–500基因的条目。每折全部程序×三个数据库×大小合格条目构成一个新的联合BH家族；普通ORA与1,000次来源表达量/检出率分层匹配置换分别校正，完整零命中和全部检验保留。

这与原[Reactome-only](deconvolution-program-evidence-results-v1.md)及[Reactome/KEGG](deconvolution-reactome-kegg-results-v1.md)是不同的校正家族。旧分析保持，不复制旧q值或把多套分析中更显著的结果合并。不同折参考重叠、程序数字未对齐，不声称跨折或全研究FDR控制。GO层级及跨库条目有大量重叠，不把多个近义命中视为独立生物发现。

## 实际结果与完整分母

共86,900项程序×条目检验，20/20案例有普通ORA的BH q≤0.05命中，14/20同时有普通ORA和匹配q≤0.05的命中。六个零匹配命中案例为Kang `1039|stim`、`1244|stim`及全部四个Baron供体，均保留完整图与表。

此前两数据库分析为21,008检验、16/20有双阈值命中；新三库家族中部分旧命中不再达到阈值，不能解释为程序或模型被改坏，也不能隐去较不利的新校正结果。未达到匹配阈值不等于没有功能；有限的置换分辨率、背景覆盖、程序大小及相关注释都限制解释。

下表是已计算的再现表中的事后例示，表示该条件下至少一个程序同时通过两项阈值的留出供体数，不要求跨折程序编号相同。它不检验control与stimulated之间的显著差异。

| 数据/条件 | GO BP条目 | 描述性再现供体数 |
|---|---|---:|
| Kang control | cytoplasmic translation，GO:0002181 | 8/8 |
| Kang stimulated | cytoplasmic translation，GO:0002181 | 6/8 |
| Kang control | innate immune response，GO:0045087 | 4/8 |
| Kang stimulated | innate immune response，GO:0045087 | 2/8 |
| Kang control | response to interferon-beta，GO:0035456 | 2/8 |
| Kang stimulated | leukocyte chemotaxis，GO:0030595 | 4/8 |

程序中存在翻译、先天免疫、IFN反应及趋化相关注释，但不是每个程序或每位供体都捕捉相同功能。完整输出还包含与样本组织语境不符的名称，例如`spermatogenesis (GO:0007283)`在control/stimulated的再现数为7/8、6/8。此类名称只说明注释基因重合，需结合具体命中基因、背景与独立观测解读，不能据此断言样本实际发生该生理过程；这些条目未从完整结果中删除。

功能图继续按普通ORA排序展示前12条，并列匹配结果；共用色阶下右图可能较暗，不等于q值恰为1或没有功能。只看左图最亮区域会夸大解释。默认首例[101 control三库功能图](../../results/native-task-records/20261209_go_reactome_kegg/3934/case0-enrichment.pdf)对应原案例顺序，不按富集效果选择供体。

## 与实际表达及组成估计的关系

原来源分配、查询拟合幅度、留出供体表达及逐基因响应四表与原两库生产者逐字节相同，已有48张对应热图可以复用。数据库扩展只改变注释/检验家族，没有改变表达观测或解卷积结果。功能富集不提供上/下调方向，也不能把查询拟合幅度直接标作通路活性。

[独立响应比较](deconvolution-response-evidence-results-v1.md)仍为13/192项方向一致性命中、8项较小类型交互无命中；[固定组成IFN实验](deconvolution-fixed-rna-mechanism-results-v1.md)仍保留最大强度下M4高于严格free的结果。新增GO不将这两项边界改写为“共同生物响应已普遍验证”，也不把Kang同条件跨供体主评测变成跨条件预测验证。Baron不构造刺激轴，技术任务不构造细胞活性故事。

## 可追溯结果

3933执行源码 `6aebcf3cfaaed0d02953148acf11e9c7500e8f23`，完成清单SHA `db6c3ef6c63db6053956a37f2b77dcac6fca19b5e42c0a3e1f3973eb9effd7ad`；注释清单SHA `3ae2fe9d1dc9f02cd2b8f5d0e5aeba1ee3f57bc66d46ae35218aa42c9b7f8ed0`。3934源码为 `035e952a86d65fa59e6639a509fb12974e997477`，不重算模型或富集。

本地采用目录为忽略的 `results/native-task-records/20261209_go_reactome_kegg/3934`，包含实际功能摘要、每程序表、覆盖、再现、20张新功能PDF及父子完成/退出记录，共30份采用文件。其`adoption.json`记录每份大小和完整SHA及服务器全产物核验；完整检验表、SVG与原程序/响应产物保留服务器。所有计算与科学作图通过Slurm，本地只校验、渲染与转录，生成物不进入普通Git。
