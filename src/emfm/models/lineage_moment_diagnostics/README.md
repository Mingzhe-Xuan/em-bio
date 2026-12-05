# 可选克隆级矩bootstrap入口

接口`diagnose_moment_contributions(G,H,sampling_declaration_supported=...,settings=MomentDiagnosticSettings(...))`，
输入为`(clones,instruments,states,states)`的有限矩贡献，返回共同算子投影、统计量、全部bootstrap样本和失败。
该入口不接收初始规模、真实状态、捕获率或生成隐属性。

沿用原`lineage_consistency.fit_shared_operator`及相同中心化Rademacher算法；
既有计数入口`diagnose_common_operator`与默认值不修改。独立入口让分档函数接入相同预算，
不是新发明的bootstrap方法。微型平滑函数例子要求统计量、p值及每个bootstrap样本与原入口完全相同。

settings只包含bootstrap/数值门槛/目录/独立性声明，不把平滑offset字段写到分档结果中。
任何bootstrap秩/条件数失败都保留None与原分母，并拒绝p值。
不支持的取样声明仍保留`bootstrap_reference_tail_fraction`作为负控制参考量，
但`p_value`/拒绝标记为None；参考尾部比例不能解释成有效统计推断。

同一barcode全部函数/状态用同一乘子，保留克隆内相关；全零贡献行显式计数后剔除。
独立克隆、有限二阶矩、稳定满秩与正确取样恒等式仍必要，没有精确有限样本水平保证。
不输出物理速率，不定位遗传记忆，也不证明EM或AI方法的必要性。
