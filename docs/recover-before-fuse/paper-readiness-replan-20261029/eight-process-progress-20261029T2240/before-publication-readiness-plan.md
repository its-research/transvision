# Recover Before Fuse：当前执行与论文收口计划

生成：2026-10-29T22:38:07.338512+08:00。观察记录：2026-10-29T20:17:23.468596+08:00；每条证据保留自己的采样时间。完整A–K尚未完成。

[持久运营计划](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/operating-plan-current.md) · [机器可读运营计划](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/operating-plan-current.json)

## 三层验收目标

**L1 完整方法**

- 每条数据集/种子/支持域链的原输入、模型、完整回放、teacher与学习式优先级独立合格
- 机制诊断、精确恢复及合法状态/动作成立；准备、来源或局部序列不替代整链验收

**L2 公平全集证据**

- I0仅在train完成资源选择并冻结，随后执行两个数据集全部主表和消融
- 同势Top-K、强单端、同资源MHT与完整恢复方法公平比较；公开方法遵循各自原生协议
- I1冻结后至少3次隔离重复，成本包含全部相关cache、因子、frontier、状态、模型与重算

**L3 可复现论文**

- 全指标、逐序列与三种子统计、配对bootstrap、正负案例、来源/执行/产物一体追溯齐备
- 明确探索性与已知重叠；不掩盖失败、不承诺实验完成必定发表；原A–K全部完成条件逐项闭合

A及适用B/C → D按数据集/种子/支持域完整链 → I0 train选择冻结 → G/H全集 → I1正式隔离成本及K统计/论文；E/F与J按各自依赖并行。

## 当前科学覆盖

| 路径 | 已核实覆盖 | 剩余 |
|---|---|---|
| teacher1337 | 10/46完整，1055事件、832675标签、29333因子行 | 36序列 |
| teacher3407 | 五项26/46、3344事件；完整六项1/46 | 完整目标/轨迹、五项、因子及混合来源消费准入 |
| 主森林2027 | 6/46完整 | 40序列，已授权一次A100完整验收 |
| V2V | 5/81单元 | 76单元，容量与姿态协议阻碍 |
| 来源读取 | rank5、rank3两组完整SHA | rank7异常终止，rank4/2未执行 |

五项覆盖沿用其记录时间；本轮新增完整六项teacher序列0。准备、来源校验、启动和CPU增长均不等于科学验收。

## 本次运行与中断

- 3090 teacher：保留四路当前计算。CPU约各1核；目标完整序列未新增。当前计数和各阶段墙钟/CPU见下方带时间戳原记录，ETA未知。
- 本机0056：PID28285消失且缺终态；最后20:05:53为31440状态，最终墙钟、CPU、退出码和原因未知。不得称为运行或合格。
- rank7来源：远端20:07:53记录exit=1，最后38,259,392,539/50,562,495,004压缩字节；整归档SHA未完成。保留部分结果，原因未知，不自动重试或前进下一rank。
- 0056中断查因：[带时间戳核验记录](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/interruption-resolution-20261029T2046/0056/interruption-resolution.json)；不计作新增完整teacher序列。
- rank7来源中断查因：[带时间戳核验记录](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/interruption-resolution-20261029T2046/rank7/rank7-cause-review.json)；不计作新增完整teacher序列。
- 3090最新真实计数：[带时间戳核验记录](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher3407-3090-optimized-restart-20261029/dispatch/attempt-observation-20261029T223531505538.summary.json)；不计作新增完整teacher序列。
- 新优化版Linux准入：[带时间戳核验记录](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher3407-3090-optimized-restart-20261029/dispatch/linux-qualification-readback.json)；不计作新增完整teacher序列。
- 混合来源实际训练入口：[带时间戳核验记录](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/priority-source-aware-transition/actual-consumer-implementation-20261029T211141.json)；不计作新增完整teacher序列。
- 0087本地报告修正版：qualified_local_complete0087_optimization；本次开始2026-10-29T20:15:29.288848+08:00；观察2026-10-29T20:41:38.020763+08:00；墙钟932.5288007079507秒。最新未知/17307标签，CPU累计未知秒（生产时间2026-10-29T20:31:01.861500+08:00）；独立读回完成=True。

3090当前生产计数及CPU（各记录时间可能不同，陈旧值不计新进展）：

- 0000：数值墙钟79140.96203994006秒，CPU累计79123.57秒；增量59.99000000000524/60.000715870410204墙钟秒。
- 0001：数值墙钟79140.97631713562秒，CPU累计79120.72秒；增量59.970000000001164/60.000701358541846墙钟秒。
- 0002：数值墙钟79140.98046449013秒，CPU累计79116.77秒；增量59.98000000001048/60.000727105885744墙钟秒。
- 0004：数值墙钟79140.96892747283秒，CPU累计79121.09999999999秒；增量59.98999999999069/60.00078821182251墙钟秒。

## 当前队列

| 类别 | 项目 | 实际状态 | 下一步 |
|---|---|---|---|
| in_progress | teacher3407_optimized_replacement | Linux_qualified_old_stopped_new8_resource_admitted_and_recomputing | 同一新任务18abed21…已在3090整机通过实际UUID/CPU/RAM/磁盘准入，八进程CUDA禁用。22:35已观察八个进程约1核/进程，0002首树验证完成但首标签未完成；其他七序列已有标签计数。继续45序列目标/轨迹/因子独立重算，完整SHA收集后与原0087、五项及原因子来源汇合；不宣称46全部通过，不自动重试。 |
| in_progress | keep_teacher3407 | new_optimized8_running_predecessor_stopped | 保留新18abed21…八进程；旧8c007e…已停止，注册产物/4791条完整停后日志和未删除的旧root保留。完成报告后全SHA读回，再与五项按序列汇合。 |
| resource_or_dependency_wait | readonly_interruption_reconciliation | read_only_evidence_complete_causes_unresolved | 0056三份已完成报告及数据库SHA保留，缺终态原因未知；rank7 exit1原因未知，仅补终态异常留存本地候选通过5组控制，未重试。 |
| resource_or_dependency_wait | teacher3407_five_scope_supplement | interrupted_unknown | 0056原数值进程与wrapper均缺失；raw/structure/causal原SHA完整，fresh_state31440不是checkpoint，action未开始；本次未重试。26份五项覆盖保留。 |
| in_progress | source_remaining23 | rank7_authorized_observed_retry_streaming | 新rank7于21:52:25通过112开始读取；21:53:58已读257032219/50562495004压缩字节、校验5个原归档文件成员，整归档SHA仍未完成。35个选定文件60056813065字节保持原绑定，仅来源读取，不计数值合格；旧失败保留，新失败不自动重试，rank4/2尚未启动。 |
| resource_or_dependency_wait | mainforest2027 | waiting_physical_A100 | 物理不重叠A100四卡空闲且输入/磁盘/CPU/GPU准入通过后，执行已批准的一次40序列重跑；保留6份完整结果。 |
| resource_or_dependency_wait | teacher1337_remaining36 | source_and_numeric_gates | 复用10份完整数值证据；其余36按来源与具体一次授权逐序列推进。来源通过不增加数值合格数。 |
| resource_or_dependency_wait | priority_linux | actual_consumer_49_controls_reviewed_waiting_complete_teacher_and_exact_Linux | 原48条件显式来源映射与冻结训练入口已实现，49项离线控制和独立代码审查完成；不再新建同义准备层。仍需真实46序列六项/因子/来源及主森林完整证据、真实任务提交/终态、精确Linux环境和一次执行授权，缺一拒绝。按数据集/种子/支持域完整链放行。 |
| resource_or_dependency_wait | teacher3407_complete_six_scope_join | waiting_target_and_five_scope_same_sequence | 逐序列连接目标/轨迹、五项、原因子和来源；完整46及混合来源消费准入均通过后才放行该训练链。 |
| needs_authorization | SparseCoop_native_integration | new_package_publication_pending | 保留已有CPU流水线对照；等待新的完整集成包具体发布授权，再执行原Linux准入及未使用的一次八卡资格。 |
| needs_authorization | V2V_unit5 | transaction272_diagnostic_pending | 等待既有具体发布及事件272单事务诊断批准；保留原逻辑预算和失败结果，不跳过失败事务。 |
| needs_authorization | M3_2027 | single_BLAS_retry_pending | 等待单线程BLAS候选专项一次批准，保持原21序列3316帧逐字节标准。 |
| needs_authorization | 0010_source_bound_parser_retry | parser_retry_pending | 等待已提出的0010解析缓存修正版暂存及一次完整重跑批准；保留原4小时上限和失败证据。 |
| resource_or_dependency_wait | V2V_pose | native_pose_contract_unresolved | 厘清作者单向变换、来源姿态及原生协议的适用性，保持原矩阵/容差；未合格前不运行原生指标。 |
| resource_or_dependency_wait | MHT_and_DMSTrack_cost | contract_and_formal_isolation_gate | 保留原MHT合同决策和失败预热重跑门槛；I0冻结后才做I1至少3次隔离成本测量。 |
| resource_or_dependency_wait | Long_SCOPE | external_asset_missing | 保持作者实现/checkpoint缺口明确；仅有文献不填原生结果，补可核验原资产后再准入。 |

当前待批仅：SparseCoop_native_integration, V2V_unit5, M3_2027, 0010_source_bound_parser_retry。3090优化后重跑及0087本地对照已有直接授权，不重复询问。

历史成功控制和失败尝试另存execution_history，不作为活任务；不能因失败记录被保留就自动重试。

## 六个交付阶段

**R0 来源、进度和授权总账**

- 61份关键证据完整SHA复核完成
- 保留所有活任务；明确可复用覆盖与原失败
- 准备下一入口，只在原授权和物理/输入准入满足时执行

验收：所有待执行单元有来源、一次授权状态和收集器。

**R1 完整训练回放与teacher收口**

- 保留3090 teacher当前任务到已授权优化替换的完整一致性、Linux准入和封存门槛满足。
- 0056本机中断无终态、rank7远端exit=1：保留证据查明原因，不自动重试或推进下一rank。
- 逐数据集/种子/支持域完成原六项与因子；原始来源SHA不替代数值结果。
- A100物理空闲和准入通过后执行2027已批准一次完整验收，保留6份已合格结果。

验收：所有所需种子teacher完整覆盖、来源SHA、目标和因子独立通过；各序列具备原六项完整独立结果及因子；按来源分别绑定，不继承主森林或其他种子结果。

**R2 机制与公开路径阻碍并行解决**

- M3严格复现和真实恢复因果链
- V2V容量与原姿态门槛问题
- SparseCoop原八卡资源/一步资格；Long-SCOPE作者资产

验收：对应阻碍通过原标准；没有资产不勾选完成。

**R3 学习式配置和资源冻结**

- 按合格完整链进行priority train/holdout选择与独立NumPy排序。
- I0：仅在train选择原支持范围内的资源与配置，冻结正式G/H的输入、模型、预算及参数。

验收：三种子优先级与合法动作、状态、成本接入独立通过；I0冻结先于G/H正式主表与消融，不用测试结果选参数。

**R4 正式主表与消融全集**

- G/H全部方法、数据集、种子和条件完整回放
- 产物逐字节读回并独立评价；不重复已合格单元

验收：完整预测、全部指标、逐序列与三种子结果。

**R5 隔离成本、统计与投稿证据**

- I1：冻结后每配置至少3次正式隔离成本测量，使用同硬件/线程/预热合同，包含全部成本。
- 配对bootstrap、表图、真实案例和失败披露
- 结论与全部证据可追溯审计，生成可复现实验包

验收：原A–K完成门槛全部满足；无局部完成替代；论文主张由实际正负结果支持。

## 原A–K完整范围

**A 现有回放和独立验收收口**

验收：每种子/配置完整来源、因子、状态、动作、输出覆盖；所有产物完整SHA与独立数值报告，而非平台completed。

**B 正式9D运动与协方差**

验收：train-only选择与完整test缓存身份；所有方法消费相同适用输入且没有未来信息。

**C 最终身份模型资格**

验收：每数据集各1337/2027/3407模型来源和逐行前向；checkpoint选择仅train开发分组，不择优报告种子。

**D 完整teacher与学习式优先级**

验收：所有适用训练序列、教师目标和因子完整；各种子独立优先级checkpoint与因果运行时接入；teacher模型目标不宣称真实身份风险；3407完整目标/轨迹与另外五项原oracle逐数据库汇合；当前45任务或46个groups完好不能替代六项完整teacher准入。

**E M0–M4机制诊断**

验收：M0/M2/M3/M4各3种子、M1一个确定性结果；原关联/预测复现标准及所有21序列3316帧覆盖；原容差下完整独立指标与可追溯因果链。

**F 精确模型与恢复机制**

验收：有来源可追溯的有效恢复而非重排序；完整理论前提、反例和真实输入/模型适用性；独立精确参照和原专项容差。

**G 两个数据集真实机制主表**

验收：同检测/embedding/运动/源输入预算；所有学习方法3种子、完整序列、独立预测与指标；V2V train/test重叠披露；额外物理session映射不新增为门槛。

**H 恢复、历史与计算分配消融**

验收：每支持域独立输入/排序/状态/成本核验；恢复有可区分贡献，不被M3修复或更强特征解释。

**I 同资源与成本曲线**

验收：资源选择不看test；完整配置、实际资源、3重复、warmup和成本归因；无并行验收污染正式资源比较。

**J 公开方法原生复现**

验收：作者版本/实际权重/原生特征/split/类/频率/ROI/runtime/预测指标全部绑定；原生与统一输入适配表分列；不能把一步资格或CPU边界对照写成完整训练。

**K 独立指标、统计和论文交付**

验收：全部核心表无缺种子/序列、无占位指标；若保留原恢复优势主张，两数据集完整方法均须在合格协议下优于强单端和同资源多假设基线；否则原论文完成门槛仍未满足；全部恢复主张有因果见证且无未来信息/历史回写；两数据集对强单端、同势Top-K、同资源MHT完整比较；不以明显FP/FN或总体质量下降换局部身份改善。

## 运行规则

- 当前执行队列只有四类；历史成功控制和已失败尝试单列保存，不反复列作活项
- 每次优先完整收集当前尝试的数值与终态，再新增优化；没有证据不标通过或运行
- 同一不变来源和已合格报告复用；合同要求的发布、传输、执行及收集SHA仍完整核验，日常状态巡检不重复读取多GB旧文件
- 既有控制通过且未改动时不重跑；优化需完整结果一致和端到端改善，观察提速不当正式隔离成本
- 原48条件实际consumer已完成49项软件控制及独立审查；只在真实完整teacher与来源齐备后验证正向消费和Linux，不再增建同义readiness层；软件准备计0个新科学验收
- 每条已合格数据集/种子/支持域链独立放行下一依赖，不等待其他无依赖链；不改变该链的全集门槛
- 每轮报告真实开始时间、墙钟、当前阶段、生产证据时间、CPU累计/增量和未知ETA；队列/创建时间不冒充计算时间

总ETA未知。两数据集完整公平主表、恢复的独立价值、真实因果案例、独立全指标/统计和成本证据同时闭合才达到论文证据齐备；实验完成并不保证优势或发表。

[完整机器可读计划](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/publication-readiness-plan.json) · [原始目标](/Users/lbin/.codex/attachments/fe7b3ffd-6692-4c11-8198-014dbd00c8f7/goal-objective.md) · [正式实验合同](/Users/lbin/thesis/tracking/recover-before-fuse/experiments.md)
