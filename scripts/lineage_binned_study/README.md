# 固定分档比较与独立确认

入口`run_study.py`只在Slurm执行；设置见[协议](../../configs/lineage-binned-study-v1.json)。
原诊断/分档统计量/生成器保持，`common.py`仅适配函数族、原观察reader与原两类分支生成器。

330数据集×3方法=990尝试：原130组只作探索，smooth-original须逐个重现原统计量、p及全部199bootstrap样本。
另外200个独立种子数据集：相关隐属性80、独立隐属性80、共同速率40。
共同速率控制只把两种生成属性的率设为相同，初始大小/状态/取样的边缘分布沿用。
相关/独立属性的率、捕获与初始设计均来自固定3500协议，不根据新数据选择。

三方法为原smooth、正确移位count-bins、不移位负控制；预算199、alpha=.05固定。
新入口`lineage_moment_diagnostics`只接收克隆级矩，不输入生成真值。
不移位控制的参考尾部比例保留，但不是有效p值；所有失败分母保持，不剪裁重抽。
原130个smooth结果逐字节复制，所有父产物先完整SHA校验。

Slurm中的命令参数：

```bash
python scripts/lineage_binned_study/run_study.py \
  --temporal-input /TASKROOT/runs/lineage-temporal-finite/lineage_temporal_20261206_v1 \
  --bounded-input /TASKROOT/runs/lineage-bounded-study/lineage_bounded_study_20261206_v1 \
  --consistency-input /TASKROOT/runs/lineage-consistency-study/lineage_consistency_study_20261206_v1 \
  --storage-root /TASKROOT --run-id lineage_binned_study_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

输出attempts/datasets/summary/config/input-receipt/prior-smooth-results/完成SHA清单与200个新NPZ或失败文件。
所有实际数组、模拟、bootstrap和批量hash在Slurm；本地只汇总标量结果并保留不透明NPZ字节。
单CPU/8G/30分钟，复用既有隔离科学计算环境，不新增依赖。
判读边界见[实验说明](../../docs/research/lineage-binned-study-v1.md)。
