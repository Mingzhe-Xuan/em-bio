# 同一标本内共享表达变化：可证伪的参考外推假设

## 为什么检验这个机制

此前独立参考外推在四个既有 benchmark 中仅 GSE220605 有微小收益，
没有达到多数 benchmark 超过统计基线的目标。每个细胞类型分别选择表达
变化方向，可能让模型用互不相容的“供体状态”解释同一个标本。
本轮检验共同标本因素能否减少这类自由度导致的比例偏差。
这是待检验的生物学假设，不是假定所有类型具有相同表达变化。

所有既有实现、默认设置、失败结果保留。这里的共同参考权重、EM、
线性外推和配对打乱分别都有先例或已有内部实现，不能单独声称算法创新。
见[已有参考容量审计](deconvolution-reference-capacity-paired-bias-v1.md)及
[独立外推完整结果](deconvolution-affine-reference-cone-results-v1.md)。

## 模型与假设边界

令所有训练参考汇聚的类型表达为 B[g,k]，真实完整配对的参考为 R[g,k,d]。
令 C[g,k,d] = R[g,k,d] - mean_d R[g,k,d]，则

    phi[g,k] = B[g,k] + sum_d C[g,k,d] rho[d]
    sum_d rho[d] = 1, phi[g,k] >= 0, sum_g phi[g,k] = 1
    p[g] = sum_k theta[k] phi[g,k], theta >= 0, sum_k theta[k] = 1.

同一个 rho 跨类型使用，但 C 按类型不同。simplex 对照要求 rho>=0；
affine 允许有符号坐标，同时每个类型表达必须物理非负。
有符号坐标不是负细胞、不是概率，也不是额外观察。
当 B=mean R 且 rho>=0，这就是既有共享 ContextMixture，测试验证其精确等价。
新的可检验差异仅是共享的物理 affine 变化空间。

CellBench/GSE 的全部真实纯参考仍进入原 pooled B。只有所有类型实际
都存在的组用于配对 C，重复填充不能充当配对证据。零或一个完整组时
变化为零，退化为固定 B。GSE 重复编号未被证实代表共同生物批次，
所以这种对应关系是可关闭、需打乱对照检验的假设。技术重复不是供体。

## EM 的确切作用

隐变量是每条 RNA 的来源类型；E 步计算
z[g,k] = (y[g]/sum y) theta[k] phi[g,k]/p[g]。
M 步更新 theta=sum_g z，并在物理约束下最小化
-sum_gk z[g,k] log phi[g,k] 的凸条件目标。
有符号参考坐标不能用作隐变量概率。每步保存条件目标、观测目标与
条件优化证书，拒绝非单调或未通过条件门槛的更新。

另用同族直接优化，辨别收益来自模型约束还是优化算法。联合 theta/rho
问题非凸；三次冻结正初值，依据合格解中的最小观测负对数似然选解。
报告的是分块驻点与局部类型秩检查，不声称联合全局最优或全局可辨识。
旧独立 affine 模型是松弛下界，另做嵌套似然一致性检查。

## 冻结实验与判断

配置为[coherent v1](../../configs/deconvolution-coherent-reference-cone-v1.json)。
Kang 原 16 pools、Baron 原 4 pools、CellBench 原 8 folds、GSE 原 6 folds；
基因、类型、训练/校准/查询角色、目标定义及校准标签预算保持。
生物学两组保留 raw/free、old log context、program-4 已有控制。
Native 保留 pooled count、strict multireference、independent affine。

新方法为 aligned/permuted × simplex/affine；typewise 循环打乱保留每个
类型的参考集合、均值、变化空间，只破坏跨类型组对应。
Kang/Baron 另有同族 affine EM（每初值最多 100 步）；native 使用直接拟合。
所有方法保留三初值、失败点、实际耗时；失败不从分母删除，也不拼接
各 benchmark 的最优方法当作一个算法。旧 donor 门槛仅作描述。

用户目标是多数既有 benchmark 总体超过 baselines，无须每组大幅提升。
若共享 affine 无法改善多数、打乱不损害结果，或只有增加成本而无比例
收益，则这个机制不作为主贡献。所有四组均为反复使用的发展数据；
本轮通过也不足以声称独立泛化、击败全部 FM 或顶会发表准备完成。

## 本轮诊断与相关工作约束

实际原版 native 轨迹的数值诊断发现：B 与参考组均值不同时，某些正的
rho 初值仍能产生负的 phi，导致开始优化之前就退出。独立 v2 配置仅增加
`feasible_source_starts=True`：沿参考初值至 uniform baseline 的线段收缩，
直到初始化物理可行；收缩量只用训练参考计算并保存，最终模型、收敛
门槛和三初值预算不变。v1 失败保留。生物学两组 B=mean R，不受该问题
影响；其 EM 的条件优化预算失败不能用 native 初始化问题解释。

前人已明确研究参考不匹配与类型表达/比例联合推断，如
[BayesPrism](https://pmc.ncbi.nlm.nih.gov/articles/PMC9046084/)。
[SWIMR](https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1012345)
在空间解卷积中同时估计多参考权重、参考内类型比例，并使用空间正则。
这些足以排除把“多参考加共享因素”笼统说成新贡献，但尚不能据此断言
具体约束族与本模型完全等价。
[ReDeconv](https://www.nature.com/articles/s41467-025-56623-1)
已将转录组大小差异及表达方差用于解卷积，不能将 RNA 产量校正本身
重新包装为创新。本轮保持原 RNA/cell 目标及外部产量校准的区别。
以上是用于约束贡献表述的原文核对，不是新颖性的充分证明。
