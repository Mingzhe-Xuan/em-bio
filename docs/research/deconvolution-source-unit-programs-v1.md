# 独立来源单位如何进入基因程序的证据？

这是原四组解卷积的可选假设，尚未取得真实收益结果。保留原计数程序、
全部默认设置与失败。两个独立设置分别是 source-unit evidence 和同一
MAP 目标的零计数隐变量折叠；两者都不是现成统计工具的原创性声明。

## 先纠正来源验证失败的解释

Slurm 3666 对 CellBench 已冻结3665结果做零重拟合诊断：8个来源几何，
5个可独立验证、共10方向，9合格。唯一未合格是 celseq2 geometry0 的
B→A：3个初始化均跑到2000步，均有完整4个硬程序，均未通过原固定点
收敛条件。因此原9/10不是空组，也不能用来证明生物学模型错误。
诊断源提交 a6b09396a538da06a2af22a31746c16270b90dfe，5个输出/溯源文件
25,470B均完整校验采用；没有新拟合或按查询精度选择方法。

## 生物学问题与可证伪假设

同一细胞的RNA可以共同反映转录状态；额外测序分子与额外独立细胞
给出的信息不同。源计数程序是否把细胞间状态变化较大的高表达基因
当成了过强的可迁移程序证据？这是另一个待验证假设，不能由上面的
数值失败推出。RNA加权来源预测好也不保证新患者RNA份额预测好。

CellBench 的纯RNA库是技术单位，可检验技术库间波动，不能称生物细胞
或患者。GSE的单一纯参考库不能估计组内独立波动；不造重复或 read
thinning。固定RNA池与新细胞总体的估计目标亦不同，下调分子证据可能
丢掉有用信息。原查询目标保持不变，以实际结果检验这项近似。

## 从分子零假设推导权重

在同一个实际 donor/type/source 内，独立单位 i 的原 panel RNA 总数
为 L_i，基因计数为 Y_ig。令 N=sum_i L_i、T_g=sum_i Y_ig、
p_g=T_g/N，单位残差 s_ig=Y_ig-L_i p_g。

条件于观测的 L 与 T，把 T_g 个该基因分子随机分配给这些单位，在
整数计数下是多元 hypergeometric，故

V0_g = E sum_i s_ig² = T_g(N-T_g)/(N-1) [1-sum_i(L_i/N)²]。

这个有限总体修正包含不等深度，不把深度差直接当细胞状态差。
在各实际来源内分别中心化，再按同一 gene/type 累加残差平方和与
V0。取 κ_gk=max(1, sum_source sum_i s_ig² / sum_source V0_g)，
源程序学习使用 X_gkd/κ_gk。κ在同一 gene/type 的所有source相同，
不会直接重写其相对来源响应。少数单位的方差估计仍可能不稳。

不足两个正RNA独立单位或 V0=0 的 gene/type，明确标记方差未估计，
权重1保留原始计数准则；这是统一的数据可用性策略，不按数据集名字
或 query 分数切换算法。重复单位ID拒绝，同表达值不自动当重复细胞。
真实单位增加仍可增加证据，不能拿复制整行计数冒充测序实验。

物理 exposure E_kd 仍来自**原始** X 的真实RNA和，不由 X/κ 求和代替。
固定 κ 后，源目标为

sum_g log sum_m ω_m exp[sum_kd (X_gkd/κ_gk) log π_mkd] + log prior。

E步归一化这些源程序分数；M步以责任加权的 X/κ 和原 exposure-centered
prior 更新 π。它是 composite/quasi objective 的 EM surrogate 单调性，
不是新的精确采样后验或 coverage 结论。GSE fractional RSEM 同样只作
working criterion。最终仍只将硬分组传给原 shared-amplitude bulk模型，
全部原始基因、参考、三次初始化、RNA份额读出和外部校准预算保持。

## 单独的精确折叠选项

所有来源计数为0的基因，其观测贡献 log sum_m ω_m=0。若仍把其程序
标签当隐变量，普通EM的ω更新含大量“上一轮ω”的自伪计数，可能变慢。
精确边际化这些无信息标签，ω只由有信息基因责任和原 prior 更新；
π更新、观测MAP目标和原RNA分母不变。两种算法从相同原始参数启动。

所有基因仍在bulk中，零源基因的归属仍由ω决定；空硬程序仍失败，
不补组、不降低原收敛标准。不承诺非凸问题到同一局部点，固定点和
优化路径差异均应报告。它是同一目标的计算选项，不是生物创新贡献。

## 固定实验与消融

- `configs/deconvolution-source-unit-programs-v1.json`：主方案，单位证据+
  折叠；`unit-only-v1`、`collapse-only-v1`同前缀配置为独立消融。
  原计数配置保持不变，不按测试精度挑选主方案。
- 原 Kang16、Baron4、CellBench8fold、GSE6fold 全部保留。与上一轮
  原计数、旧common/type程序、匹配随机、pooled/template及旧强对照比较。
  多数原benchmark改善即可，不新增逐供体大幅改善门槛。
- 来源A/B分别估计自己的权重；验证侧仅作预测评分及原depth offset。
  保存所有权重、单位可用性、失败分母、两种来源加权指标及时间。
  query标签不学程序，native校准仍只有原预算。固定panel不是嵌套选择。
- 同时报告源准备、验证、bulk拟合、template种子成本；新方法仍非
  RNA-origin bulk EM，不据此完成强基础模型适配或cold-start比较。

实现边界见 [source unit model](../../src/emfm/models/source_unit_programs/README.md)
和 [source adapters](../../src/emfm/evaluation/source_unit_programs/README.md)。
最近的[原计数结果](deconvolution-count-supported-programs-results-v1.md)只有
2/4强基线胜出。本次权重若失败继续保留，并检验别的明确生物假设。

标准方差权重、conditional mixture 和 collapsed EM 已是已有统计概念。
发表贡献仍需由“为何哪种单位决定可迁移解卷积证据”的新机制、可检验
推导及原benchmark稳健收益建立；目前没有足够证据宣称顶会创新成立。
