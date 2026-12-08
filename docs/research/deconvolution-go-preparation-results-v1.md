# GO BP / Reactome / KEGG：固定注释准备

2026-12-09，Slurm3932实际退出0。固定原始GAF和ontology先经SFTP临时文件及完整源/目标SHA采用，再在Slurm中完成版本匹配、祖先传播和GMT构建。该结果是注释准备，尚不是程序富集、通路活性或生物机制验证。

[联合注释清单](../../configs/program-human-go-reactome-kegg-snapshot-v1.json)为实际生成清单的逐字节副本，SHA-256为 `3ae2fe9d1dc9f02cd2b8f5d0e5aeba1ee3f57bc66d46ae35218aa42c9b7f8ed0`。三个数据库分别保留13,799个GO BP非空条目、2,874个Reactome条目和Enrichr的320个KEGG_2021_Human条目。GO BP数量是原注释集合数量，不是本任务中已通过背景/大小筛选的检验数，更不是显著功能数。

GAF声明ontology版本2026-07-26，生成时间2026-07-28 19:42，与固定go-basic匹配；资源下载日期另记，不把它写作更晚的数据库发行。实际读取910,476行，接受204,891条正向人类BP注释，排除703,993条非BP、1,497条NOT和95条非法symbol记录，未遇到未知GO ID。仅沿`is_a`/`part_of`传播，不沿`regulates`传播；不猜测obsolete替换或symbol别名。

接受的原注释包括IEA及ND等证据代码，完整计数在准备审计中。不能将它们全部称作直接实验验证，也不能用数据库注释证明本模型学到了因果通路。当前精确symbol映射继续保留覆盖不足和未映射项。

后续在原20个程序案例上另行执行三数据库的联合BH家族及表达/检出率匹配置换。原Reactome-only和Reactome/KEGG结果、程序、预测及主表保持；不复制旧q值，不把三套分析拼成更显著的发现。GO结果未实际通过完整验收前，论文仍标为待完成。

构建使用源码 `bc61f77bd3d0cafc4b53d0217608e2fd4682a7e4`、[原始资源清单](../../configs/program-human-annotation-resources-v1.json)及[可选准备入口](../../scripts/program_evidence/README.md)。3932完成清单SHA为 `2d3c13452831d344b3c22ce250ff09c596b5246c4f2cf1fee1695ba648ae036c`，全部产物已在服务器核验；本地采用的清单、准备审计、完成与退出记录4文件位于忽略目录 `results/native-task-records/20261209_go_preparation/3932`，均通过完整SHA。先前网络失败3789/3919及原始临时文件保留，不改写为成功。

后续3933/3934已完成[原20案例三库联合分析及图形验收](deconvolution-go-reactome-kegg-results-v1.md)；准备阶段记录与原始资源保持。
