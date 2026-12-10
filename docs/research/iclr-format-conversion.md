# ICLR 版本与可编辑源码

已新增 ICLR 2027 官方单栏匿名审稿版本，原 MDPI 版本保留。
最终正文为 7 页，包含声明、49 条参考文献和附录共 24 页。
实验数值、四个任务和方法设置沿用已核验的原稿。

## 直接编辑与编译

完整目录为 [`docs/paper/iclr/`](../paper/iclr/README.md)，已经展开，
无需解压。主入口是 [`main.tex`](../paper/iclr/main.tex)，
正文分别存放在 `sections/`，参考文献在 `references.bib`，
五张 PDF 矢量图及其 SVG 源图在 `figures/`，完整计时表在 `tables/`。

```powershell
cd "E:\课业\三秋\统计算法基础\proj\docs\paper\iclr"
F:/Anaconda/python.exe compile.py --tex-bin F:/texlive/2025/bin/windows
```

输出为 `docs/paper/iclr/build/main.pdf`。使用其他计算机时，安装 TeX Live
或 MiKTeX 后，在该目录运行 `python compile.py` 即可。编译脚本运行
pdfLaTeX 与 BibTeX，保留用户对正文、文献、图表的修改，不读取实验数据，
不重新生成配图，也不需要联网。完整操作说明见该目录的 README。

## 已交付文件

- [最终 PDF](../../output/pdf/cspa-iclr/cspa-iclr2027.pdf)
- [完整源码备份包](../../output/pdf/cspa-iclr/cspa-iclr2027-source.zip)
- [输入一致性证明](../../output/pdf/cspa-iclr/source-reproduction-proof.json)

这些生成物和 PDF/SVG 配图保留在本地交付目录，按仓库规则不提交到普通 Git。
可编辑的 LaTeX、文献、表格、编译脚本和官方模板文件已提交；如需搬到其他
计算机，可复制整个本地 `docs/paper/iclr/` 目录或使用完整源码备份包。

## 核验结果

实际编译使用与本地相同的 `compile.py`。完整备份包的 35 个文件与展开目录
逐字节一致，其中 28 个 LaTeX、参考文献、模板及图形输入均与实际编译记录
的 SHA-256 一致。全部 24 页已渲染检查；正文三张图和一张主表均在计入的
7 页内，每页至多两张图、两张表。49 条参考文献的标题均在 PDF 中出现，
没有未解析引用、缺字或越界文本。原稿的 40 个主表数值保持一致。

源码版本：`8361b343e6239653e3dab72380bd251446381aa3`。

PDF SHA-256：
`65b85de5e15c4f372d51e09e02a24e213b31415989426f31731a4adae23a005e`。

完整源码包 SHA-256：
`6b2e7ed93770f2a45244ac98f2b1972b56284690316a8ec77af2523aff8377fe`。

模板规则来源为 [ICLR 2027 官方作者指南](https://iclr.cc/Conferences/2027/AuthorGuidelines)，
官方模板文件保留原始字节，校验信息见
[`template-manifest.json`](../paper/iclr/template-manifest.json)。
