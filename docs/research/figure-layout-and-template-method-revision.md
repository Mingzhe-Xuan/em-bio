# 紧凑配图与统一条件模型修订记录

本页记录该次配图与 Method 修订的历史交付；下方论文和源码链接指向其保留版本。
最新标题、引言与创新定位修订及当前 PDF 见
[程序引导适配修订记录](program-guided-framing.md)。

本次完成五张论文配图的紧凑排版，并重写 ICLR 版 Method 及数学附录。
最终 PDF 正文 7 页，含声明、49 条参考文献和附录共 25 页。
实验设置、拟合算法及原稿 40 个主表数值保持一致；本次没有开展随机种子重复实验。

## 配图

五张图统一子图边框、尺寸、行列对齐、字母标号和图例位置，收紧行列间距，
缩短重复坐标标签。功能展示中的长通路名称使用在图注中定义的缩写，
原始通路选择、统计值和展示对象保持一致。流程图中的公式同步采用新 Method 符号。

论文使用紧凑 ICML 风格；Nature 风格同时保留。所有单图均有 PDF 和可编辑 SVG：

- [ICML 风格五图合集](../../output/pdf/cspa-iclr/icml-figure-gallery.pdf)
- [Nature 风格五图合集](../../output/pdf/cspa-iclr/nature-figure-gallery.pdf)
- [论文实际使用的配图目录说明](../paper/iclr/figures/README.md)
- [可选排版模块及复现接口](../../scripts/manuscript/README.md)

新增 `--layout aligned` 为可选设置，原始排版路径仍保留。
数值图的数据没有改变；最终流程图增加公式间距，并经过文本边界和重叠检查。

## Method

[正文方法源码](../paper/iclr/sections/02-method.tex) 按四节组织：
Problem Formulation、Count-Supported Program Learning、
Program-Conditioned Deconvolution、RNA Contribution Recovery。

两阶段都采用同一个实际 gene-by-template 矩阵及 template 下标 `c`。
每个 template 对应实际 cell-type/source 对，`k(c)` 保留类型分块。
第一阶段直接建立按类型分块的条件多项混合模型，用 MAP-EM 学习来源分配模式和基因划分；
第二阶段对每个程序的 bulk 总计数条件化，消除共享幅度，用程序内表达比例估计混合坐标，
再恢复适配幅度和 RNA 贡献。正文保留 Equation (1)–(5)。

明确说明第一阶段向第二阶段传递的是基因划分；`pi` 和 `omega` 是聚类参数，
不用于预测 query 幅度。Query 中跨类型共享幅度是额外的工作假设，
不能由 reference 中允许类型特异分配的模型直接推出。

[数学附录](../paper/iclr/sections/appendix.tex) 给出 MAP 目标、完整更新、
计数加权 KL 解释、条件似然与原 profiled objective 的等价性，以及零计数和 RNA 归一化边界。
Poisson 仅作为可选解释置于附录，不引入未拟合的主模型参数。
[扩展方法](../paper/iclr/sections/extended-method.tex) 解释原实现中的重复列表示，
以及合并这些别名模板后目标、预测概率和 RNA 贡献不变的原因。

29 项针对性测试通过，其中 6 项直接对照实际算法，验证重参数化后的目标、
先验、EM 更新、梯度、条件化、RNA 贡献及重复列合并关系。
官方模板字节、49 条引用、40 个主表数值及受保护文件检查均通过。

## 交付和直接编译

- [该次完整论文](../../output/pdf/cspa-iclr/revisions/before-program-guided-intro-20261211/cspa-iclr2027.pdf)
- [该次完整独立源码包](../../output/pdf/cspa-iclr/revisions/before-program-guided-intro-20261211/cspa-iclr2027-source.zip)
- [该次编译输入一致性证明](../../output/pdf/cspa-iclr/revisions/before-program-guided-intro-20261211/source-reproduction-proof.json)
- [已展开的可编辑 LaTeX 目录与说明](../paper/iclr/README.md)
- [LaTeX 主入口](../paper/iclr/main.tex)
- [保留的首版转换记录](iclr-format-conversion.md)

在项目根目录执行：

```powershell
F:/Anaconda/python.exe docs/paper/iclr/compile.py --tex-bin F:/texlive/2025/bin/windows
```

输出为 `docs/paper/iclr/build/main.pdf`。复制完整源码目录到其他电脑后，
安装 Python 和 TeX Live 或 MiKTeX，在该目录执行 `python compile.py` 即可。
编译不读取实验数据，不重新生成配图，也不覆盖用户对 LaTeX 的修改。

最终源码包的 35 个文件与外露目录逐字节一致，28 个实际编译输入的 SHA-256
全部匹配编译记录。全部 25 页已渲染并检查；三张正文图和主表均在正文 7 页内，
49 条参考文献标题完整，无未解析引用、缺字或越界文字。
原 MDPI 版本和修订前 ICLR PDF、源码包及一致性证明均保留。
生成的 PDF、SVG 和源码包按仓库规则仅在本地交付，普通 Git 发布研究代码和文本源码。

随后按用户要求，`output/pdf/cspa/` 中的 MDPI 两份正文、补充材料、
两个图集和独立源码包也已同步为紧凑配图与统一 Method。
两份正文各 16 页、补充材料 8 页；详见
[MDPI 交付记录](../paper/english/release-notes.md)。

实际编译源码：`2e93013e4d54153203dd502a960a3a7999356824`。

PDF SHA-256：
`6b6d412ebd0e17584a76b5d40f312ab8221a5f5204ffb70933e0e0f93bd6c511`。

完整源码包 SHA-256：
`bff13d53420cca6231668e52c5b2d30439f479a9dd8f6afd2dca0a053b0dd4ec`。
