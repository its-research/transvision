# Recover Before Fuse 当前执行与论文目标

记录：2026-10-29T21:21:12.220875+08:00。本文件保留完整 A–K，事实以所链接的时间戳证据为准；不恢复自动推进。

## 三层可验收目标

**L1 完整方法（A, B, C, D, E, F）**
- 每条数据集/种子/支持域链的原输入、模型、完整回放、teacher与学习式优先级独立合格
- 机制诊断、精确恢复及合法状态/动作成立；准备、来源或局部序列不替代整链验收

**L2 公平全集证据（G, H, I, J）**
- I0仅在train完成资源选择并冻结，随后执行两个数据集全部主表和消融
- 同势Top-K、强单端、同资源MHT与完整恢复方法公平比较；公开方法遵循各自原生协议
- I1冻结后至少3次隔离重复，成本包含全部相关cache、因子、frontier、状态、模型与重算

**L3 可复现论文（K）**
- 全指标、逐序列与三种子统计、配对bootstrap、正负案例、来源/执行/产物一体追溯齐备
- 明确探索性与已知重叠；不掩盖失败、不承诺实验完成必定发表；原A–K全部完成条件逐项闭合

## 最短依赖路径

A及适用B/C → D按数据集/种子/支持域完整链 → I0 train选择冻结 → G/H全集 → I1正式隔离成本及K统计/论文；E/F与J按各自依赖并行。

I0 属于资源选择阶段；必须先于正式 G/H。I1 属于资源测量阶段；冻结后至少三次隔离重复，不能用当前共享机器运行时替代。

## 当前优先顺序

1. **最高优先：执行用户刚授权的3090 teacher优化后重跑。** 本地0087两阶段完整对照及SHA已通过，546.63→383.93秒、降低29.8%，逐标签结果一致。19成员优化包已获批发布并完整SHA读回；同镜像Linux完整0087准入任务7e68c2d8dffe44dea5e14537a0c9f391于21:14:07实测：原版numeric 17,307标签完成，墙钟576.510秒、CPU576.321秒；trajectory最新4,000/17,307（21:13:39），候选尚未开始。实际对照21:03:39开始，已运行627.595秒；平台起算墙钟1,006.582秒包含约378.987秒对照前准备，另列而不冒充数值计算耗时。完整对照、实际入口442原因子和独立读回均未完成，ETA未知。通过后保存旧结果，再切换为8进程；条件满足前保留旧任务。优化重跑授权已收到，新失败仍不自动重试。
2. 0056与rank7只读查因已完成，但根因仍无充分证据。0056保留三个完成scope及数据库SHA；rank7终态异常留存候选通过本地控制，未执行重试或下一rank。
3. **原48条件实际混合来源consumer已实现，49项离线控制及独立代码审查完成。** 两批11+35真实producer来源和冻结consumer训练来源分别绑定；仅替换一个准入调用，原训练、选模和导出AST保持。审查发现的实际manifest来源/recipe缺口已修复并加入拒绝控制。下一步是收口真实46序列六项/原因子/来源与主森林完整证据，再验证正向消费及精确Linux合同；未生成训练manifest、未训练、未增加科学验收，不再新建同义准备层。
4. 主森林2027保留一次授权，等待物理不重叠 A100 四卡及完整资源/输入准入。
5. Sparse 新包、V2V 事件272、M3 单线程BLAS、0010 parser四项保留原待批状态，不重复索取授权。

## 观察到的科学覆盖

| 路径 | 完整或分项覆盖 | 下一缺口 |
|---|---|---|
| teacher1337 | 10/46 完整 | 其余36序列来源与数值验收 |
| teacher3407 | 五项26/46，3344事件；完整六项1/46 | 目标/轨迹完成、五项中断调查、原六项及因子汇合 |
| 主森林2027 | 6/46 完整 | 40序列，A100准入后已授权一次 |
| V2V | 5/81 单元 | 容量事务、姿态原生协议、完整剩余单元 |
| 原始来源 | 2/5组完整SHA；rank7异常终止 | 失败原因与下一尝试授权；rank4/2条件授权未使用 |

26份五项不等于26份完整teacher，来源组完成不等于数值验收。总ETA未知。

## 减少管理开销

- 当前执行队列只有四类；历史成功控制和已失败尝试单列保存，不反复列作活项
- 每次优先完整收集当前尝试的数值与终态，再新增优化；没有证据不标通过或运行
- 同一不变来源和已合格报告复用；合同要求的发布、传输、执行及收集SHA仍完整核验，日常状态巡检不重复读取多GB旧文件
- 既有控制通过且未改动时不重跑；优化需完整结果一致和端到端改善，观察提速不当正式隔离成本
- 原48条件实际consumer已完成49项软件控制及独立审查；只在真实完整teacher与来源齐备后验证正向消费和Linux，不再增建同义readiness层；软件准备计0个新科学验收
- 每条已合格数据集/种子/支持域链独立放行下一依赖，不等待其他无依赖链；不改变该链的全集门槛
- 每轮报告真实开始时间、墙钟、当前阶段、生产证据时间、CPU累计/增量和未知ETA；队列/创建时间不冒充计算时间

## 不可缩减的论文范围

A 回放验收；B 正式9D运动及协方差；C 最终身份模型；D 全量teacher与学习式优先级；E M0–M4诊断；F 精确恢复；G 两数据集正式方法主表；H 全部恢复/历史/分配消融；I train资源选择冻结及隔离成本；J 各公开方法原生复现；K 独立指标、三种子统计、真实正负案例和可复现实验包。

SPD已见探索性和V2V已知重叠必须披露；原生方法与机制表分开，缺失公开实现不能用文献数值替代。实验完成不自动证明恢复优势或论文接收。

[机器可读当前运营计划](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/operating-plan-current.json)

本轮实现与观察证据：

- [49项离线控制](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/priority-source-aware-transition/actual-consumer-offline-controls-20261029T211141.json)；[最终实现说明](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/priority-source-aware-transition/actual-consumer-implementation-20261029T211141.json)；[独立审查及已修复项](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/interruption-resolution-20261029T2046/actual-consumer-independent-review.json)。
- [Linux 21:14:07实际进展](/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher3407-3090-optimized-restart-20261029/dispatch/linux-current-summary-20261029T211407.json)。这是进行中的优化资格对照，不能作为完整teacher验收。
