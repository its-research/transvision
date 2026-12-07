# 发表计划、执行交接与证据导航

本目录包含持续积累的执行记录。整理日期为 2026-11-09，以下链接按用途组织；记录时间和实时任务状态需要分别核对。

2026-11-27，V2V 全部 **81/81** 个单元已按[修订 CI 口径](V2V-ci-reference-revision-validation-20261124/project-acceptance-reference.json)通过六项验收并完成来源汇合，待验收 0。[81 单元最终验收明细](V2V-ci-reference-revision-validation-20261124/final-acceptance-81.md) · [总覆盖索引](V2V-ci-reference-revision-validation-20261124/revised-coverage-index.json) 九组均已通过真实预测转换验收，涵盖 7,687,730 个预测框。正式指标回执与主表进度见逐组记录。[九组正式指标核对](V2V-ci-reference-revision-validation-20261124/nine-cohort-formal-metrics.md)

11月13日历史覆盖 **15/81、2,991事件、344,634因子行**。单元15和16通过独立验收并完成来源汇合。见[总覆盖索引](V2V-fifteen-qualified-units-coverage-20261113.json)。

11月10日历史覆盖 **10/81、1,944事件、218,014因子行**。单元10六项独立验收及来源汇合已完成。见[十单元覆盖索引](V2V-ten-qualified-units-coverage-20261110.json)。

## 主入口

| 查阅目的 | 文件 | 使用方式 |
| --- | --- | --- |
| 0010 收口、Teacher1337 25/46 合格 | [25序列正式索引](teacher1337-full-acceptance-20261110/original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json) | 2026-11-10 15:11 北京时间外置完整读回通过，剩21序列 |
| V2V 81/81 单元最终验收 | [81 单元最终验收明细](V2V-ci-reference-revision-validation-20261124/final-acceptance-81.md) · [总覆盖索引](V2V-ci-reference-revision-validation-20261124/revised-coverage-index.json) | 11月27日核验，17,937 个事件、2,084,455 条因子行，剩余 0 单元 |
| V2V 同协议对照与计数 | [原生 3D 主表](V2V-ci-reference-revision-validation-20261124/native-methods-comparison.md) · [BEV 辅助指标对照](V2V-ci-reference-revision-validation-20261124/native-methods-trackeval-comparison.md) · [配对跟踪消融](V2V-ci-reference-revision-validation-20261124/native-pair-ablation-comparison.md) · [名义延迟配对](V2V-ci-reference-revision-validation-20261124/native-delay-effect-comparison.md) · [原生计数与误差分解](V2V-ci-reference-revision-validation-20261124/native-methods-operating-counts.md) · [剩余实验](V2V-ci-reference-revision-validation-20261124/remaining-experiments.md) | 主方法、learned+CI、M0–M4 正式和辅助回执各 63 组已归档，固定种子 1337 可直接复用 21 组。后续实验延期 |
| V2V 历史快照（11月13日） | [十五单元来源汇合](V2V-fifteen-qualified-units-coverage-20261113.json) | 11月13日核验，2,991事件、344,634因子行，剩66单元，单元5和14待验收 |
| V2V单元9终态与单元10接续 | [单元9验收](V2V-unit9-continuation-20261110/README.md)、[单元10交接](V2V-unit10-continuation-20261110/README.md) | 单元9生产及六项独立验收完成；单元10按空闲四卡要求推进 |
| 全部 A–K 要求与发表计划 | [publication-readiness-plan.md](publication-readiness-plan.md) | 从此入口跟随完整计划指针 |
| 完整计划正文 | [publication-readiness-current-20261102.md](publication-readiness-current-20261102.md) | 查依赖、验收范围与最终表图要求 |
| 最新接续与已核实变化 | [当前进展记录](publication-readiness-current-20261103.md) | 先读11月10日V2V更新；后文按时间保留历史 |
| 任务和授权状态 | [next-authorized-actions-handoff.json](blanket-approved-remote-dispatch-20261101/next-authorized-actions-handoff.json) | 先查 `authoritative_current_status`，再核对最新具体授权及执行记录 |
| 2026-11-07 接续记录 | [next-executable-actions-20261107.md](next-executable-actions-20261107.md) | 定位此前任务与证据，实时状态需刷新 |
| 早期运行日志式计划 | [operating-plan-current.md](operating-plan-current.md) | 保留了较早运行状态，结合内部时间阅读 |
| 跨任务验收来源 | [A–K 汇合记录](../full-A-K-post-optimized-audit-reconciliation-20261021.json) | 沿具体收据、来源和原产物继续核验 |

## 论文证据与结论范围

| 内容 | 文件 |
| --- | --- |
| B/C 结果复用及论文结论 | [BC-reuse-and-paper-claims-current-20261103.md](BC-reuse-and-paper-claims-current-20261103.md) |
| 指标与数据暴露边界 | [K-metric-and-exposure-claim-boundaries-20261103.md](K-metric-and-exposure-claim-boundaries-20261103.md) |
| 模型复用范围更新 | [manuscript-model-reuse-scope-refresh-20261107.md](manuscript-model-reuse-scope-refresh-20261107.md) |
| 全部A–K要求、论文声明与缺证据对应 | [11月9日论文证据核对](paper-claim-to-evidence-audit-20261109.md) |

## 具体任务入口

| 工作线 | 定位入口 |
| --- | --- |
| Teacher1337 / 0040 收集与来源汇合 | [终态收集清单](0040-terminal-collection-checklist-20261106.md)、[来源到索引交接](0040-source-to-index23-runtime-handoff-20261106.md) |
| Teacher1337 / 0094 已授权首次验收 | [实际容器、来源传输与收集交接](0094-authorized-continuation-20261109/handoff.md) |
| Teacher1337 / 全部46序列验收接续 | [11月10日接续与证据](teacher1337-full-acceptance-20261110/README.md)；0094已完成来源及24序列汇合，继续剩余22序列；正式合格数见主入口 |
| Teacher 单次数值读取候选 | [完整集成合同](teacher-single-numeric-pass-candidate-20261102/full46-integration-contract.md)、[尚缺资格范围](teacher-single-numeric-pass-candidate-20261102/scope-and-unclosed-qualification.md) |
| 主森林完整验收修复范围 | [重跑与独立收集审核](mainforest-frozen-reference-module-closure-repair-20261102/full46-retry-and-independent-collection-review.md) |
| V2V、SparseCoop 及其他接续任务 | [任务授权交接](blanket-approved-remote-dispatch-20261101/next-authorized-actions-handoff.json)、[接续记录](next-executable-actions-20261107.md) |

## 新记录如何归档

- 一次尝试使用一个带任务范围和日期的目录，投递身份、开始与终态、产物清单、SHA 读回及验收收据在该目录内建立关联。
- 更新主入口时引用原收据路径，写明观测时间、验收范围和仍缺的门槛。
- 历史版本与失败目录保留原位；冻结来源、模型、收据及运行脚本的路径变更须先完成依赖核对。
- Mac 承担文档编辑、任务编排与字节传输。实验计算、数值验收和完整 SHA 校验按已批准路由执行。

[返回 Recover Before Fuse 文档入口](../README.md) · [返回全仓库文档导航](../../README.md)
