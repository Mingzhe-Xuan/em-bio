# 可直接修改、独立编译的 ICLR 版本

论文标题为 **Gene Program-Guided Adaptation for Multi-Reference RNA Deconvolution**。
方法名为 **GPGA（Gene Program-Guided Adaptation）**。引言与摘要突出程序级适配、
条件组成推断及 RNA 贡献恢复；计数模型和标准 MAP-EM 用于学习共享结构。

这份目录使用 ICLR 2027 官方**单栏**模板。原来的 MDPI 稿保留在
`../english/`。正文、文末附录、参考文献、配图和表格均在本目录内，
编译不需要访问服务器、实验结果目录或互联网。

## 编辑位置

| 文件 | 内容 |
|---|---|
| `main.tex` | 主入口、标题、作者字段、宏包、章节顺序 |
| `sections/00-abstract.tex` | 摘要 |
| `sections/01-introduction.tex` | 背景和动机 |
| `sections/02-method.tex` | 方法和公式 |
| `sections/03-evaluation.tex` | 实验设计 |
| `sections/04-results.tex` | 结果、主表和正文配图 |
| `sections/05-discussion.tex` | 讨论与结论 |
| `sections/statements.tex` | AI 使用、伦理与可复现性声明 |
| `sections/appendix.tex` | 推导、完整结果与实验细节 |
| `references.bib` | 可编辑的参考文献 |
| `figures/` | 本文实际使用的 PDF 矢量图和可编辑 SVG |
| `tables/` | 可编辑的完整计时表 |

## 编译

安装 TeX Live 或 MiKTeX，确保 `pdflatex`、`bibtex` 可用，然后运行：

```powershell
cd "E:\课业\三秋\统计算法基础\proj\docs\paper\iclr"
python compile.py
```

本工作区的 TeX Live 路径也可显式指定：

```powershell
F:/Anaconda/python.exe compile.py --tex-bin F:/texlive/2025/bin/windows
```

输出为 `build/main.pdf`。脚本自动运行四轮 pdfLaTeX 和一轮 BibTeX，
检查未解析的引用和正文九页限制；它不会重新生成配图或覆盖你的 `.tex`、
`.bib`、`.svg`、`.pdf` 配图及表格修改。编译日志保存在 `build/`。

也可在本目录直接使用标准命令：

```text
pdflatex -no-shell-escape main.tex
bibtex main
pdflatex -no-shell-escape main.tex
pdflatex -no-shell-escape main.tex
```

这组命令输出本目录的 `main.pdf`；`compile.py` 将输出整理在 `build/`。
修改 SVG 后，请将修改后的图另存为同名 PDF，LaTeX 使用 PDF 配图。

## 模板与内容

官方模板原文件为 `iclr2027_conference.sty`、`iclr2027_conference.bst`、
`fancyhdr.sty` 和 `natbib.sty`，校验信息见 `template-manifest.json`。
通常只需编辑正文、文献和图表，无需修改这些模板文件。

本版采用官方匿名审稿模式，作者字段暂时隐藏。依据
[官方作者指南](https://iclr.cc/Conferences/2027/AuthorGuidelines)，
投稿正文限九页，参考文献及其后的附录另计。配图使用已核验的紧凑 ICML
风格矢量图，Nature 风格另存于本地交付目录。Method 统一使用 template
下标与两阶段条件多项分布；原始实验数值、四个任务和算法设置保持一致。

## Biological applications

The main application section and figure present islet metabolic associations
and subject-held-out blood immunophenotype prediction. Complete comparisons,
scale grids, reference-design sensitivities and readout-refit intervals remain
in the appendix. Blood readouts explicitly use training-donor flow labels.
The aggregate input is `applications-evidence.json`; the standalone source
archive includes every vector required by direct `compile.py`.
