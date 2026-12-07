# 同一拟合点的更紧证书：不改参数、不降低验收标准

Slurm3643 诊断发现 GSE 的 `Mix4_b`、CellBench 失败前缀中的 `B7`／`M11` 均已取得物理可行且类型可辨识的 SLSQP 解，未找到可行下降方向，但原数值对偶上界略高于 $10^{-6}$。例如 `Mix4_b` 的残差范数约 $5.553\times10^{-7}$，原界 $1.110\times10^{-6}$ 主要来自乘数 2。

原证书的 2 是有效但偏松的统一坐标范数上界。保留所有原默认值和旧实验，将以下推导作为单独可选的**证明重放**，不是新统计模型。

## 范数上界

令 $Q_k$ 为已保存的各类型基，$\eta_k=Q_kb_k\ge0$，且 $\sum_k\|\eta_k\|_1=1$。若 $\lambda_{\min}(Q_k^TQ_k)\ge L>0$，则

$$\|b\|_2^2=\sum_k\|b_k\|_2^2
\le\frac1L\sum_k\|\eta_k\|_2^2
\le\frac1L\left(\sum_k\|\eta_k\|_1\right)^2=\frac1L.$$

因此可用 $C=1/\sqrt L$ 代替 2。正交基的 $L$ 近于 1。程序对每个已保存的 Gram 矩阵使用 Gershgorin 下界，并扣除 dot-product 误差和计算下界的浮点余量；不简单把数值算出的最小特征值当成精确证明。对于 $G$ 行基，使用 $\gamma_{2G}=2G\epsilon/(1-2G\epsilon)$ 和对角项推导每项 dot 误差上界，随后扣除列数倍该界及保守行运算余量。非正下界不予验收。

原 proper objective 梯度为 $g$，原非负锥乘子为 $\lambda\ge0$、质量约束乘子为 $\nu$，原残差 $r=g-B^T\lambda-m\nu$。对全部可行点有

$$g^Tb\ge\nu-C\|r\|_2.$$

新全局 gap 为 $g^Tb-\nu+C\|r\|_2$，接受阈值仍为 **$10^{-6}$**。这通过更紧的有效几何界改进证书，不改变误差容忍度。

## 重放边界

只读已锁定的 CellBench3642／GSE3641 全部已保存拟合点、参考基、对偶和原始输入。重新核验逐类型非负、质量、参数对应的 RNA 份额、proper NLL、梯度对偶残差和类型读出。参数、坐标和原始 RNA 预测**均不修改**，没有优化、删样本或依据外层误差挑选解。

通过新界后，以原允许的校准样本和原公式重建八折／六折结果；之前已有可用预测的折必须逐项重放。任何仍不合格的点继续使整折不可用。原 2 上界、原失败标志和完整轨迹永久保留，供消融与审查。

原生拟合共 732 个去重观测，重放只增加证书检查成本，不能将原拟合时间说成零。全部真实数值重放通过 Slurm；源码、配置、SHA 和独立退出记录完整保存。

实现：[重放模块](../../src/emfm/evaluation/affine_reference_cone/recertification.py)、[运行入口](../../scripts/affine_reference_cone/recertify_native.py)、[配置](../../configs/deconvolution-affine-recertification-v1.json)。
