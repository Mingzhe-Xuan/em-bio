# 参考差异方向外推：固定四组 benchmark 的可选实验

本实验实现[已提出的生物学机制与数学反例](deconvolution-affine-reference-cone-hypothesis-v1.md)。新个体同类细胞的表达可能超出少数参考供体的凸包，原模型可能通过比例代偿；候选模型允许在原参考张成空间内外推，但强制每类、每个基因的 RNA 贡献非负，最后按每类实际贡献质量读出 RNA 份额。先直接检验这个统计表示，不把普通凸优化或 EM 当作创新。

## 用户更新后的目标

主要目标是**在多数既有 benchmark 的总体误差上优于 baseline**，不要求每个 benchmark、每个供体都大幅提升。Kang、Baron、CellBench、GSE220605 分别作为四组结果报告；技术平台、状态、内层池或重复不另算新增 benchmark。原 6/8、3/4 逐供体门槛继续输出，作为稳定性描述，不再用作进入主 benchmark 的前置否决。完整数值合格仍是宣称胜负的必要条件，旧的负结果不改写。

## 统计与数值约束

目标与[假设文档](deconvolution-affine-reference-cone-hypothesis-v1.md)一致：$\eta_k=R_kc_k\ge0$，总质量为 1，最小化原观测概率的每 read 负对数似然。$c_k$ 可以有负值，但不是负细胞或负 RNA。每类型用 SVD 正交基表示，参考投影误差与秩阈值显式保存；检查数据零空间是否会改变类型质量读出。

先从已付费的严格非负多参考拟合初始化，SLSQP 最多 2000 步。域外 trial 用光滑延拓避免非法对数；**最终概率、似然和证书均用原始公式，没有截断概率**。任何参数修复只允许显式与严格正参考锚点混合，保存混合量和原 proposal。若最终全局 gap 未达 $10^{-6}$，最多 1000 次可行 Frank–Wolfe 线搜索，之后仍失败就记录失败，不调阈值。

独立 LP oracle 给出数值对偶下界。约束按正参考锚点缩放以避免低丰度基因上的绝对 LP 容差被误当成物理可行；保存时对偶乘子转换回原贡献约束。以正交基和总质量得到坐标范数上界 2，使用 equality dual 减去两倍 dual residual 范数作保守线性下界。最终 proper objective 的全局误差界、类型可辨识性、逐类型逐基因非负和总质量全部必须合格。优化器 success 本身不算合格。

## 原生物供体诊断

Kang 原 16 pools / 8 donors，Baron 原 4 pools / 4 donors，保持基因、参考、原查询观测和 RNA 来源真值。复用已锁定 3634 的 60 个 raw/log-context/four-group 拟合，核验原 free 与嵌套似然；新模型做 20 次拟合，共输出 80 行。参考构建继续整体排除查询供体，两种状态均排除。没有新数据、纯查询类型锚点、标签或外层真值参与拟合。

## CellBench 与 GSE220605

沿用 `original_mixture_tasks` 的全部原 8 折／6 折、所有原基因和训练／校准／评价角色，校准算法与标签预算不变。CellBench 的参考按已存在的训练 RNA 输入量分组，GSE 的纯细胞系参考按已存在的重复编号分组；这些是技术／输入条件重复，**不能称为生物供体差异证据**。

原 pooled reference 每类型每基因总伪计数 0.5 保持不变，分组时只把它平均分给该类型实际存在的 $D_k$ 个组。因而原 pooled 谱可以由新分组谱按实际平滑后 RNA 质量非负混合精确还原；程序强制核验这一点。每类使用全部实际存在的参考分组，缺失的类型／输入量组合不补数据。矩形张量接口需要等宽时，只复制已有列作数值 padding，赋予原 pooled 还原权重零；不增加张成空间、源文库或观测，类型内 SVD 去除这些重复方向。

三个方法完整比较：原 `pooled_squarem`、新增 `template_strict` 非负多参考凸组合对照、`affine_cone` 外推模型。这样能区分“使用多个参考”与“允许沿差异方向外推”。GSE 的 RSEM count 权重原样保留，若非整数则显式记为工作似然而非独立 UMI；不取整。最终 CellBench 仍评价原名义 RNA 质量份额，GSE 仍经原训练校准评价名义细胞数份额，不把原始 RNA readout 直接拿去冒充细胞数。

原 pooled benchmark RMSE 必须重放 CellBench 0.0761697204、GSE 0.0191257779（容差 $10^{-7}$）。每折先拟合原允许的所有校准与查询样本，按原标签拟合来源 yield，再评价原查询；相同参考／样本可缓存，但只去重计算，不交叉使用校准标签。任何方法的任一必要拟合失败，该折保留失败，不能只算成功行。

保存每次拟合与失败、完整预测、校准、split 身份、参考分组及成本。大 gene 数贡献以**保存的原正交基和拟合坐标**无损表示；LP 对偶仅把精确零项稀疏编码，不丢非零值。实际数组读取、拟合、结果数值分析均通过 Slurm。

多数总体胜出之后，仍需对照其他已有强统计方法和实际 FM 结果、公平计时、参考噪声敏感性与文献等价性，才能组织论文。没有独立生物机制证据或新颖性结论从这个实验设计自动成立。

实现：[模型](../../src/emfm/models/affine_reference_cone/README.md)、[评测](../../src/emfm/evaluation/affine_reference_cone/README.md)、[运行](../../scripts/affine_reference_cone/README.md)、[配置](../../configs/deconvolution-affine-reference-cone-v1.json)。所有旧实现/defaults 不变。
