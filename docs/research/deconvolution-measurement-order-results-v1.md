# 测量顺序假设：校准验证及原任务评测

状态：原8fold校准检验已完成；尚无本方案的query准确率结论。支持很弱，
不能据此宣称测量机制成立。下一步单独检验原CellBench/GSE的完整query。

动机、模型及识别边界见[原方案](deconvolution-measurement-order-next-v1.md)。
所有设置独立可关闭，旧count/source-program实现和默认不变。

## 已完成的校准检验

Slurm3683，实际源码`51b3a6ce8146dc69b1f0c9f78a549aff609d9f9b`，exit0，
2026-12-07 13:37:13Z至13:37:20Z。1CPU/8GB，生产者计时6.65秒，无新包/GPU。
七个输出文件共62,375字节已通过SFTP临时文件和完整SHA-256核对采用。
原cache完整验证；全部8fold，mixture 1拟合、mixture 2评分，query计数与
标签不参与统计。每个划分的两种MLE均达到事前梯度驻点标准。

|方法|合格fold|等well、等fold验证NLL|
|---|---:|---:|
|未校准线性|8/8|8.0810318853|
|同标签线性yield-MLE|8/8|8.0798218072|
|power+yield-MLE|8/8|8.0797061227|
|平衡anchor的普通gene-bias控制|8/8|8.0852179479|

power相对matched linear胜5/8，平均差−0.0001156844848167，幅度很小。
CEL-seq2四个beta分别0.9909650、0.9932411、0.9981475、1.0076055，接近线性；
SORT-seq分别1.0658727、1.0668278、1.0610061、1.4252573。顺序为held输入量
3.75/7.5/15/30pg。所有beta在固定R下的局部条件信息检查合格，但跨fold
变化不能当独立生物重复，也不能假定共享power一定可迁移到新RNA量。

gene-bias控制没有在该验证上获益，但它与power的参数量不同；这不是
排除所有基因偏差或证明特定UMI物理机制。模型改善的主要部分来自类型
yield的似然校准，不能把这部分归于非线性，也不保证比例误差改善。

## 接下来的比例误差检验

见[单独固定协议](../../configs/deconvolution-measurement-order-query-v1.json)。
仍用原CellBench8fold和GSE6fold，所有原genes/reference/calibration/target。
现在使用原任务规定的完整训练校准角色，不增加label budget。三种方法：
旧count EM/SQUAREM加原mean/log-ratio校准；同信息线性yield-MLE；power-MLE。
先完成校准及预测，最后才使用query真值计算原equal-composition/equal-fold
RMSE。旧pooled-count精度必须完整复现，不能按新测试分数选family或删fold。

每个query使用对称多start SLSQP、simplex可行性及事前first-order residual。
非线性情况下这个残差不提供全局最优保证；该方法不是EM更新。GSE是
fractional表达working score、目标为nominal cell fraction；CellBench目标为
RNA mass。二者不能混称同一RNA计数似然或同一生物重复层次。

query结果尚未产生。原四组既有count方案仍只有2/4胜强统计基线，强FM
全面替代、完整cold/warm成本与顶会创新性仍未达成。power mean、MLE和
多start优化不是原创声明；如果该检验失败，保留方案与负结果继续研究。
