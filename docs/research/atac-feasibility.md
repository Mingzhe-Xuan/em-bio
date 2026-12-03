# sciPlex-ATAC：备选任务的初步可行性

状态：仅完成公开资料核查，尚未下载／验证矩阵或运行模型。它不是当前 RNA
负结果的独立复制，也不是已证明 EM 更优的任务。

2026-12-03补查：官方GEO文本与补充文件目录可直接取得（本地仅缓存文本
元数据），确认A549、四药物／DMSO或EtOH、GRCh38处理，以及最终cellMetaData
包含质控／hash身份。独立`md5sum.txt`请求404，目录未列该文件；这只说明
该路径未提供摘要，不能宣称全站没有校验信息。peak／GeneScore疑点仍须真实
文件内容验证，尚未下载任何ATAC矩阵或片段。
[GEO完整文本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5401969&targ=self&form=text&view=full)，
[官方文件目录](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5401nnn/GSM5401969/suppl/)

## 生物问题与动机

问题是预测未测药物剂量下的染色质可及性分布，输出为可及性及其群体分布，
不以细胞分类为目标。正式论文在同一 A549 四药物实验中描述了不同响应形态：
Dex 的响应较接近两个状态，SAHA 则呈随剂量变化的轨迹。该观察为检验
“状态比例变化是否足以预测部分响应”提供外部依据，但这种生物学差异本身
已被原作者报告，不能作为我们的新发现。
[正式论文](https://link.springer.com/article/10.1186/s12864-023-09832-1)

## 现成文件与未完成的完整性检查

GEO 的化学筛选样本是 GSM5401969，属于 GSE178953。目录列出以下文件；
大小为网页近似值，不是本地完整文件验收结果。
[GEO 样本页](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5401969)

| 文件 | 公布大小 | 用途 |
| --- | ---: | --- |
| GSM5401969_sciPlex2_peak_matrix.mtx.txt.gz | 39.3 MB | 候选峰矩阵 |
| GSM5401969_sciPlex2_peak_matrix.rows.txt.gz | 约 1 MB | 候选特征身份 |
| GSM5401969_sciPlex2_peak_matrix.cols.txt.gz | 44.1 KB | 细胞身份 |
| GSM5401969_sciPlex2_cellMetaData.txt.gz | 900.4 KB | 处理与质控标签 |
| GSM5401969_SC2.fragments.txt.gz | 914.5 MB | 重建统一 cCRE 特征 |

目前有一个需要优先排除的疑点：网页中 peak 与 GeneScore 矩阵及行／列文件
的大小几乎一致。不能仅凭文件名认定峰坐标与矩阵正确。正式采用前必须检验
压缩完整性、矩阵维度／非零项、特征实际内容、条码一一对应、剂量／溶剂／
重复来源，以及低质量／双细胞排除。原始分析入口见
[作者仓库](https://github.com/gregtbooth/sciPlex-ATAC)。

## Foundation model 与采用门槛

EpiAgent 提供扰动响应预测示例，但要求统一 cCRE 特征、相应 TF-IDF／token
预处理；现成峰矩阵不能直接冒充原生输入。其仓库仍列出旧 Torch／CUDA 安装
示例，因此在 5090 上须另行验证兼容运行时。2026 年修正过可影响插补的频率
文件，复现时需固定含修正的版本。连续剂量条件与目标输出还需检查实际接口，
目前不能把它列为已就绪的比较模型。
[官方仓库与更新](https://github.com/xy-chen16/EpiAgent)

只有在训练数据可支持该假设、强基线有竞争性且任务匹配的 FM 能公平运行时
才启动正式比较。尤其要加入“合并所有正剂量”的经验基线：若 Dex 的可及性
本来随正剂量近乎不变，简单合并就可能解释预测，不能把这种容易条件包装成
EM 的必要性。新的统计方法筛选也须保留全部失败、冻结规则后再独立验证。
