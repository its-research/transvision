# Recover Before Fuse · CVPR 2017 研究稿

本目录使用用户指定的 **CVPR 2017** 官方 LaTeX 模板，不是 CVPR 2027 模板，也不表示拟向已结束的 2017 会议投稿。英文正文完整成稿；实证尚不齐备，不能作为投稿就绪稿。

对比算法已扩展为 [4 个核心 + 2 个补充强对比](../sota-comparisons-20260914.md)：CoopTrack、SparseCoop、Long-SCOPE、DMSTrack，以及 TSA Graph Lap-CoMOT、CoTrack。方法选择已整理；本项目比较实验均待完成。

- `main.tex`：摘要、引言、相关工作、理论、方法、已有负结果、完整实验设计、局限和结论。
- `supplement.tex`：完整误差证明、反例、前沿质量推导、在线流程、实验网格及验收要求。
- `preamble.tex`：共同宏；保留官方双栏 review 样式。`DRAFT` 不是有效投稿编号。
- `references.bib`：论文参考文献。
- `build/main.pdf`、`build/supplement.pdf`：编译产物，受现有 `build/` 忽略规则管理。

正文 `Pending`、表格 `P` 均表示 **待完成**，不是 0、实验失败或已确认无效。已有 SPD 机制诊断单独列为探索性历史结果；不同候选协议的新基线结果不能直接填入该表。既有论文与旧 EventTrack 结果未覆盖，研究代码仍只放在 transvision。实验保持暂停。

## 编译

在本目录运行（TeX Live + latexmk + BibTeX）：

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build supplement.tex
```

没有改动学位论文的 Makefile、latexmkrc 或现有入口。

验证记录（2026-09-14）：TeX Live 2025 / pdfLaTeX 编译成功；正文含参考文献共 7 页，补充材料 4 页，均为 Letter 双栏。逐页检查公式、图表和页边界；无未定义引用或 Overfull 溢出。保留官方旧 `eso-pic` 包内部提供 `everyshi` 的兼容警告及少量 Underfull 排版提示，未为消除提示修改上游样式。已有 M0–M4 均值和样本标准差对照原 JSON 核验。本轮未运行跟踪实验、未提交或推送。

## 待完成清单

| 实验/交付 | 当前稿件如何处理 | 完成条件 |
|---|---|---|
| 冻结后端 M0–M4 | 写入已有负结果；披露 M3 严格复跑异常 | 不能称为完整因果链证明 |
| 穷举与合成 | 区分已存局部证明测试和待完成场景网格 | 独立完整历史/动作 oracle、全场景、反例与资源记录 |
| 学习式恢复方法 | 给出完整目标规格，不冒充已全部验收 | 生命周期、合法动作状态重放、窗口交接、审计接通 |
| 优先级学习 | 目标、监督和对照已设计，待完成 | train-only/OoF 教师、正例质量、三种子训练与冻结 |
| SPD 方法主表 | P | 同输入强单端、MHT、JPDA/PKF、Top-K、完整方法的合格比较 |
| V2V4Real 主表 | P；采用官方 test | 数据/重叠/检测器来源审计、训练内选择、冻结后最终评价 |
| 恢复消融 | P | 不恢复、固定顺序、上界优先、学习优先、MHT 扩容 |
| 同资源结论 | P | 无暂停/竞争污染，计入前沿、因子、状态、神经计算和重放 |
| 公开方法表 | P | 分清原协议复现与统一输入适配，不拼接文献数字 |
| 真实图示 | 规格已写，图未伪造 | 成功与失败案例、质量界、资源曲线、删失错误片段 |

## 数据与证据边界

只评价 car。SPD 官方 train 开发、已见 val 探索性评价，排除 test/test_A；V2V4Real 官方 train 开发、官方 test 冻结后最终评价。两数据集类别映射与原生 AMOTP 定义分别记录。

历史诊断：[`../mechanism-results.md`](../mechanism-results.md)。表内三种子均值/样本标准差来源：

- `../../../evidence/clearml/eventtrack-full-train/mechanism-evaluation/comparison/comparison.json`，SHA256 `d8702ae4acb27ab2e167d0d5b751bcf817d8f6a51230a571653be039abc47c3f`。
- `../../../evidence/clearml/eventtrack-full-train/birth-score-evaluation-20260912-v1/comparison/comparison.json`，SHA256 `0b984e6d566bac9d1045f348e510a551ac3a593e64e8e2882c309968418163f3`。
- `../../../evidence/clearml/eventtrack-full-train/recoverable-hypotheses-theory-verification-20260912-v1.json`，SHA256 `d054c651f6e51f7b84bf46ef82d2f0bbf3892d59cab961743dc91596b7a356b6`。

以上相对路径均从本目录计算。数字是已有封存描述性证据，不是本轮重跑或新方法收益。

## 模板来源

[官方 author guidelines](https://cvpr2017.thecvf.com/submission/main_conference/author_guidelines)；[官方 author kit](https://cvpr2017.thecvf.com/files/cvpr2017AuthorKit.tgz)，下载日期 2026-09-14。官方规定正文不超过 8 页，参考文献可另占页；补充材料独立编译。这里使用的是排版版本，引用研究保持其真实年份。

上游 `cvpr.sty`、`cvpr_eso.sty`、`eso-pic.sty` 和 `ieee.bst` 原样保留，未改页边距、字号或双栏宽度。

| 上游文件 | SHA256 |
|---|---|
| author kit tgz | `8e74b3a7f096a5626f16e26f0545b6115bf0b5dc5b41ccc7d1bd52a69fa9b1e5` |
| cvpr.sty | `e4e810d0a0051dbf3101abfb0f486a84e15182e7ca0b6b3c8c410a569abc2ebe` |
| cvpr_eso.sty | `d198f4c276516b07fcd6200246c0aec3380dca3bd64f872f4b2adf9c74d59183` |
| eso-pic.sty | `d56872a5b96c3d3aae9cf88db07896047b52c55358189f22828d90ecdaba9fb4` |
| ieee.bst | `88a77e2739a8411a161025d3455a6331bffe6a3207e551c470aeb1bac85181d5` |
