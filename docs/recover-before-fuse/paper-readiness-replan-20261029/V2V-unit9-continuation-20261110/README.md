# V2V 单元 9：生产完成，独立验收通过

## 2026-11-10 11:50来源汇合完成

原八单元证明、单元9全部55份注册产物和原81单元执行清单已在112完整SHA核验并汇合。正式覆盖为 **9/81、1,830事件、208,506因子行**，剩72单元；合格编号为0、1、2、3、4、6、7、8、9，保留单元5缺口。见[九单元总覆盖索引](../V2V-nine-qualified-units-coverage-20261110.json)，SHA `c1395b44259f375edf0529ad3e9f71a1453a5e7d5dcf3a4ebc8f77c2209ee352`。下方“汇合待完成”是11:48历史状态；没有重算原单元。后续见[单元10交接](../V2V-unit10-continuation-20261110/README.md)。

## 2026-11-10 11:48北京时间终态核对

原生产 Task `d3a1c0f3992548e28ec09dca460e069d` 于10:59:35.675成功完成。独立验收 Task [`639a2c973f504e68a4d5c55f5ff97b01`](http://10.100.35.118:8080/projects/8b764cc64f514cf3bafabc4db763c038/experiments/639a2c973f504e68a4d5c55f5ff97b01/output/log) 自动接续，11:03:15.415由 `ubuntu26-2:gpu0,1,2,3` 接取，11:24:48.339成功完成。

147事件、12,189因子行的六项检查全部通过，原容差保持，监督器退出码为0。接续器于11:28:20完成55份注册产物的完整SHA读回及清单/收据关联校验，正常结束；本轮11:48在112重新核对全部55份保存文件的大小和SHA，均一致。终态证明位于112的 `unit9-independent-registered-readback-once/registered-readback-complete.json`，六项原证明为同目录 `unit9-collection--independent-output-prefilter--unit9-six-checks-terminal-full-readback.json`。

单元9验收结果已出来；当前接续状态为 `registered_readback_complete_formal_join_pending`，总覆盖索引仍待与既有八单元来源汇合，不将本次通过视为全部81单元或正式指标完成。平台及接续状态见[11:47终态快照](observation-20261110T114728.json)。以下保留运行过程记录。

08:49:42北京时间[再次只读核对](observation-20261110T084942.json)：同一生产 Task 仍为 `in_progress`，四卡运行时准入通过；原接续进程存在，08:47:53记录仍在等待原生产终态。没有重复提交，正式覆盖仍8/81。

## 2026-11-10 08:46 北京时间已核实状态

- 生产 Task：[`d3a1c0f3992548e28ec09dca460e069d`](http://10.100.35.118:8080/projects/8b764cc64f514cf3bafabc4db763c038/experiments/d3a1c0f3992548e28ec09dca460e069d/output/log)。08:36:07.596 由空闲的 `ubuntu26-2:gpu4,5,6,7` 接取，状态为 `in_progress`。
- 队列为 `GPU4-2080ti`。提交前核对了四卡组、八卡 worker、队列积压和心跳；未抢占其他任务。生产容器再次核对四张物理 GPU UUID、无已有计算进程、原生磁盘、有效内存及原容量门槛。
- 初始化已结束，生产入口已执行。注册了 9 份产物；112 已完整 SHA 读回 `runtime-admission-result` 与 `complete-unit-resource`。四张 GPU 的原运行时控制均通过，每卡 93 行；这不等于 147 个正式事件已经完成。
- 生产前报告可用磁盘 `5,563,594,158,080` 字节、MemAvailable `57,527,803,904` 字节。原生产入口仍要求有效内存超过 8 GiB、磁盘超过 `456,649,250,158` 字节，没有增加 CPU/RAM 硬限制。
- 本单元固定 seed1337、序列 `testoutput_CAV_data_2022-03-15-09-54-40_0`、delay100000us、147 事件、12,189 因子行。原 work-cap65536、语义 atol/rtol `1e-8`、因子 atol/rtol `1e-4` 保持。
- 正式已验覆盖仍为 **8/81、1683 事件、196317 因子行**。本单元生产、独立验收及正式来源汇合尚未完成；ETA 未知。

本轮用户指示为“推进V2V”，随后回复“同意”，并明确要求在 ClearML 寻找空闲四卡 worker。本轮具体执行命令已获批准，范围为单元9首次生产和一次独立验收；不复用单元8次数，不重算单元8，不自动重跑失败任务。

## 已完成的前置收口

原来源预检 Task `12e5a29665434234883c957f6e2b4a46` 实际于 2026-11-09 15:17:19.414 完成。本轮在112运行原封版收集器一次，1129字节报告完整 SHA 为 `891f1143cabc62ea546aa1b3ffcfaf7d93ccc28bca6f26ff66eddf7a5463c28b`，原来源及候选代码检查通过。没有再次发布包或提交来源预检。

科学入口以已成功单元8为基础，仅更新单元范围、包/源码绑定与本次预检身份；调度资源检查直接复用已封版的单元9预检函数，允许经核对的任一空闲四卡组。112 上通过 1 个授权正例、14 个授权拒绝、3 个路由正例、8 个路由拒绝检查。独立入口反向 AST 对照一致，原生产源码和11成员包字节不变。

## 接续观察器

112 目录：`/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109`。

08:42:51 启动 `unit9_chain_controller_20261110.py`，PID `1503768`；08:46 查询确认进程存在，状态为 `waiting_original_production`。控制器 SHA 为 `ab9f044e757369701f807b1f19af915f220cd7d9ead0390b8bafe31bedc937e6`。

它每300秒读取原 Task；生产成功且四卡资源重新满足门槛后，调用封版调度器提交一次独立验收。独立入口保留完整归档 SHA、成员大小与精确容量检查、原六项数值检查及终态 SHA 收集。成功后控制器完整读回注册报告，核对清单与终态收据引用；此收集接口已用单元8的真实已验报告和53份小产物清单验证。模型和 oracle 计算均在 ClearML 四卡 worker，112 仅进行编排与报告校验。

后续应读取以下现有句柄，不重新启动控制器或再次提交生产：

- `unit9-chain-controller-current.json`：当前接续状态。
- `unit9-production-submission.json`：唯一生产 Task。
- `unit9-independent-submission.json`：独立阶段提交后才存在。
- `unit9-independent-registered-readback-once/registered-readback-complete.json`：独立成功后的完整注册报告读回。
- `unit9-chain-controller.log`：控制器日志。

`needs_attention` 表示出现失败或需要处理的异常，控制器不会自动重试。`registered_readback_complete_formal_join_pending` 仍要求独立审核并与既有八单元来源索引汇合后，才可更新正式覆盖为9/81；控制器不自行更新总覆盖或宣布A–K完成。

## 本地保存证据

| 内容 | 文件 |
| --- | --- |
| 实际运行、资源报告与控制器状态 | [08:46观测](observation-20261110T084601.json) |
| 预检完整收集证明 | [complete-source-preflight-readback.json](complete-source-preflight-readback.json) |
| 预检原报告 | [namespace-preflight-report.json](namespace-preflight-report.json) |
| 入口准备和正反例检查 | [unit9-scientific-entry-preparation-20261110.json](unit9-scientific-entry-preparation-20261110.json) |
| 唯一生产提交记录 | [unit9-production-submission.json](unit9-production-submission.json) |
| 接续观察器启动与验证 | [chain-launch-on112.json](chain-launch-on112.json) |
| 外置工作区保存后由112核验的字节/SHA | [saved-evidence-readback-on112.json](saved-evidence-readback-on112.json) |

生产源码 SHA：`301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd`。

独立入口 SHA：`b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c`。

调度器 SHA：`bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af`。

[返回执行导航](../README.md)
