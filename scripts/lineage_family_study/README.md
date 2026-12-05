# 未知后代分布的受控验证

入口`run_study.py`仅在Slurm执行；[协议](../../configs/lineage-family-study-v1.json)固定24组、96次拟合。
`common.py`生成已测即移除的数量观察和无界几何后代，reader只读observed early/late/design，
按早期>=2入组，保留晚期0。初始N/取走/留下/活跃族的生成审计数组保存但不进入拟合。

训练技术capture为.4/.8，独立留出克隆使用未在训练出现的.6；三者都作为已知测量元数据给所有方法。
已知metadata不包括真实初始数量、其分布或后代参数；这些仅在所有拟合结束后用于oracle与受控误差评分。
固定source克隆数，不为获得某个入组样本量而重抽；巨大后代资源失败不截尾不剪裁。

四方法为正确EM、同似然direct、忽略早期入组的EM负控制、均值/离散度均可变化的条件NB。
主指标是独立留出克隆mean negative log p(Y|X,design)。
所有不收敛与预算失败保留，候选预测分数单独标记，不能当有效MLE或按候选挑方法。
同一数据集的common-converged比较与全部失败分母一起报告。

在Slurm入口中使用：

```bash
python scripts/lineage_family_study/run_study.py \
  --storage-root /TASKROOT --run-id lineage_family_study_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

复用现有隔离numpy/scipy环境，CPU1/8G/30分钟；没有GPU或新依赖安装。
输出原始NPZ、每方法完整fit JSON、紧凑attempts、datasets/summary/config及完成SHA清单。
所有实际模拟、训练、评分与批量hash在Slurm。本地只读标量结果及不透明NPZ字节作SFTP完整验收。
这不是FM比较或真实生物发现，解释见[研究设计](../../docs/research/lineage-family-study-v1.md)。
