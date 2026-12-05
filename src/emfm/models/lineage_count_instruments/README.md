# 观测克隆大小分档函数（独立可选统计量）

用途：在大小相关传播备择下，检查平滑函数是否混合了有区分力的计数区间。
仅实现统计量，不替代旧诊断/权重/EM，不声称已改善有限样本功效。

接口`count_bin_contributions(early,late,settings=CountBinSettings(...))`。
输入为对齐的整数`(clones,states)`观察计数，输出两个`(clones,bins,states,states)`数组及声明。
不输入初始规模、捕获率或生成隐属性。后续诊断应以同一barcode为cluster联合重抽样，
已在[独立有限样本管线](../../../../scripts/lineage_binned_study/README.md)接入相同预算的bootstrap，
冻结协议已执行，[结果](../../../../docs/research/lineage-binned-study-results-v1.md)未支持功效改进，
所有旧函数和本分档消融仍保留。

对正整数计数分档I，函数为`f_I(X)=X/T * 1{T in I}`，零向量映射为0。
H贡献为`Y X^T/T * 1{T in I}`；G贡献为
`(X X^T-diag X)/(T-1) * 1{T-1 in I}`。T<2时G为0。
早期矩分档的自变量也须减1，不仅分母减1；`unshifted_negative_control`故意省略该分档修正。

默认档位为1、2、至少3。bins可配置为覆盖全部正整数的连续分区；不同分区须独立记录，
不得看测试真值挑边界。各档总和严格恢复旧c=0统计，即使同档位负控制也有同样总和，
所以只检查总和正确不足以检查每档恒等式正确。
全局零/单例仍无贡献；交集、内生捕获、状态相关物理取样和克隆异质传播声明保留为控制。

仅有精确破坏性取样机制与接口检查。更强假设、有限样本误报/功效、真实生物学及创新边界
仍待验证，见[假设说明](../../../../docs/research/lineage-count-bin-hypothesis-v1.md)。
