# LaTeX 报告工程

本目录是课程实验报告的 LaTeX 草稿工程，与 `reports/README.md` 中的章节分工一致。各成员只修改自己负责的章节文件。

## 目录结构

| 路径 | 内容 | 负责人 |
|---|---|---|
| `main.tex` | 主文件：封面、目录、章节与附录入口 | 组长 / 全员 |
| `preamble.tex` | 宏包、页面样式与模板辅助命令 | 组长 / 全员 |
| `sections/cover.tex` | 封面 | 全员核对 |
| `sections/abstract.tex` | 摘要与关键词 | A 汇总，全员修改 |
| `sections/01_intro_data.tex` | 第 1 章 问题与数据 | A |
| `sections/02_preprocessing_features.tex` | 第 2 章 预处理与特征工程 | A |
| `sections/03_methods_design.tex` | 第 3 章 方法与实验设计（3.1 A，3.2 B，3.3 C） | A / B / C |
| `sections/04_model_results.tex` | 第 4 章 模型对比与调参结果 | B |
| `sections/05_ablation_final.tex` | 第 5 章 消融实验与最终测试结果 | C |
| `sections/06_error_analysis.tex` | 第 6 章 误差分析 | C |
| `sections/07_conclusion.tex` | 第 7 章 结论 | A 汇总，全员修改 |
| `sections/08_team_reproduction.tex` | 第 8 章 分工与复现说明 | 全员 |
| `sections/09_appendix.tex` | 附录：结果文件与图表清单、配置快照 | 全员核对 |
| `sections/references.tex` | 参考资料 | 全员 |

## 编译方式

推荐使用 **XeLaTeX**（需支持 `ctexart` 的 TeX Live 环境）：

```powershell
cd reports/latex
latexmk -xelatex main.tex
```

或手动编译（交叉引用需编译两次）：

```powershell
xelatex main.tex
xelatex main.tex
```

清理辅助文件：

```powershell
latexmk -c
```

## 模板使用说明

- **待补内容**：搜索 `\todo{...}`，填入自己的结果后删除该命令。
- **负责人标记**：每节标题下的灰色“本节负责人”由 `preamble.tex` 中的 `\showownertrue` 控制；定稿时改为 `\showownerfalse` 即可隐藏。
- **图片占位**：当前使用 `\figplaceholder{说明}{高度}` 保证没有图片时也能编译；图片就绪后，将占位替换为 `\includegraphics[width=0.85\textwidth]{文件名}`，并把图片放入 `reports/figures/eda/`、`reports/figures/modeling/` 或 `reports/figures/evaluation/`。
- **数字可追溯**：报告中的每个数字都应来自 `results/` 下的结果文件，并在表注中标注来源；不要手填与结果文件不一致的数字。
- **测试集纪律**：本地测试集（`artifacts/features_v1.parquet` 中 `split == "test"`）只在最终评价阶段使用一次，报告中的最终测试结果应来自 `results/final_test/final_metrics.csv`。
