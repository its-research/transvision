# teacher2027 分序列数值验收

## 联网准备

用 `python3 build_binding_entry.py /tmp/teacher2027-full-bindings.py` 生成可登记为 ClearML `script.diff` 的独立准备入口。构建仅写本地文件。远端入口固定核验 A100 GPU4–7 worker、镜像、原注册代码及实际 XFS。它从现有生产任务和已完成的四 rank 字节回读任务获取小证据，执行原生产脚本中的 `teacher_admission`，向本次任务的 `full-bindings` artifact 写出证据与代码路径、固定 SHA。

`final-oracle-handoff.json` 为 2026-11-15 03:10:24 UTC 原命令完整输出中的 3491 字节。SHA-256 为 `1b6ac357ab07098b16441b0e7440e5d1abc0d6426717a2f340a05a518a68b636`。`readback/summary.json` 的原始 204 字节及 `readback/registered.json` 均通过该 handoff 的历史 SHA。完整 8 文件的 SHA 包括四个已复验 rank 清单、生产 receipt 和 source manifest。

## 数值执行

先核验合成准入及独立回读，通过独立诊断解决 0010 的 exit 139。联网 supervisor 在取得这些证据后启动每个数值子进程。对 0010 先做完整六阶段，取得独立回读收据后执行其余 45 项。

1. 通过 ClearML agent 将准备任务的 `code`、`evidence` 各自只读挂载，并封住其 cache 别名。将冻结 namespace 挂到 `/Volumes/Data/test/recover-before-fuse`，输入挂到 `/inputs`。生产根的规范路径必须仍为 `/clearml_agent_cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c`，其所有别名均只读。每项获得独占可写输出目录。
2. 由已准入的 supervisor 设置限制及专有可写目录，捕获完整输出流与真实进程退出码。其子命令为 `python -IB /teacher2027-code/numeric.py --code /teacher2027-code --evidence /teacher2027-evidence --inputs /inputs --production /clearml_agent_cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c --output OUTPUT --sequence SID --prerequisite-sha SHA --reserve-bytes BYTES`。SHA 来自独立读回的 full-bindings 回执。使用已核准的 wrapper 和本次挂载实测结果。每项使用冻结原始 helper，它校验七个 native 成员、factor 及六阶段数值结果。输出报告仍需独立读回。
3. supervisor 以原 `low_disk_storage.track_child` 登记子进程，用 `prepare_cleanup_plan` 或对应的已审查调用创建带清单的证据。每项的独立 reader 完成完整回读并登记 ACK 后才可按原 `cleanup_after_ack` 释放已保留原件的重复负载。当前候选按序列单任务预算计算，0010 的数据库与两条流共 6,556,606,669 字节，峰值 0002 为 115,578,603,854 字节。原 planner 另计 6,253,719,470 字节的 oracle 预算以及显式保留量。多项并行时 supervisor 必须另做并发总预算和实时监控。

## 最终独立回读

在独立 ClearML 任务初始化后调用 `join_final.join(args)`。其输入为准备任务的代码、证据、原始输入和 46 份独立 ACK。映射为由调用方验证后固定 SHA 的 JSON 数组，每行含 `sequence_id`、`producer_task_id`、`producer_entry_sha256`、`reader_task_id`、`reader_entry_sha256`、`ack_sha256`、`ack_key`。每项的落地点为 `receipts/SID/ack.json` 及独立读回的 `receipts/SID/members/`，保留归档成员的原始相对路径。单份映射中的 producer 可以覆盖多项，每序列需要独立 reader 收据。应从已批准的任务绑定构造映射，并为其确定独立 SHA。

程序复核每项 reader 的 ClearML 当前注册信息、实际零退出、原报告 SHA、精确覆盖和唯一性，再调用冻结的 `verify_completed_acceptance.py`。最终需外部读回 `final-verification.json`、46 份报告和正式 checker 退出证据，然后才能更新合格索引。


## 四卡队列上的三个独立任务

已有绑定任务为 `5d2133a250ea4ec68294527c88db9d49`，入口 SHA 为 `a96a2155f57d12aca43f7055ccdd09013c50f339db356b0166ec3a70247318d3`。其成功时直接沿用 `full-bindings` 和只读目录。若准备任务失败，保留失败证据并排查实际错误。新执行入口嵌入当前 numeric.py，读取该绑定目录内的原冻结 verifier、原始 handoff 及 prerequisite。

`python3 build_sequence_entry.py CONFIG.json NEW_DIRECTORY` 生成一个自包含脚本和其 ClearML task 定义。三个模式为 `producer`、`reader`、`cleanup`。均需固定 `sid`、`bindings_sha256`、`reserve_bytes` 与 `evidence_limit_bytes`，单位为字节。producer 还需 `admission`（已通过的 split-diagnostic 完整 binding）、`action`（其终态任务、脚本和回执）和 `previous_cleanup`。0010 的 previous_cleanup 为 null，其余序列按 ID 排序并依次绑定上一序列真实 cleanup 回执。reader 绑定 `producer`，cleanup 绑定 `producer` 和 `reader`。这些三字段对象的字段名均为 `task_id`、`entry_sha256`、`receipt_sha256`。

producer 等待真实离线子进程并上传完整日志、compact evidence 和 `numeric-run.json`。reader 只读挂载该专属输出，获取终态 producer 的已登记归档至 EOF 并独立回读原七个文件和三个派生数据文件，成功后登记 `ack`、`independent` 和 `child-exit`。cleanup 从 ClearML 独立核验已完成的 reader 及保留证据，固定路径并再次核对 inode 和完整统计。它只释放证据中列出的、与只读源 SHA 一致的三个重复文件。清理前中止会保留文件，逐文件执行状态写入本次清理目录。每项独占自己的固定目录；发现已存在的工作不自动重启。

当前代码默认每次制作一个任务定义。提交侧在 ClearML 检查目标队列、重叠 worker、相同任务名及现有工作，并在实际登记后对照 definition.json 的入口 SHA、镜像和挂载参数。全部完成并核验最终 checker 之前，任何阶段均不会更新合格索引。


## 幂等调度客户端

示例为 `python3 advance.py --action-intent ../split-diagnostic-run/intent-名称.json --journal /独立持久目录`。默认只查 ClearML，输出下一阶段、当前任务 ID 和已通过序列数。显式加上 `--enqueue` 才能注册符合前置条件的新任务。加上 `--watch` 按 `--poll-seconds` 持续推进，默认一小时。所有 remote 操作通过 ClearML。本机经导入实测的客户端为 `/Users/lbin/.local/share/clearml/venv/bin/python`，ClearML 2.1.5 和 requests 2.34.2。系统 Homebrew Python 缺少 ClearML SDK。

控制器读取真实诊断的绑定、出口和完整 action 回执，从生产、独立 reader、cleanup 三份终态回执生成后继绑定。每个阶段的持久意图在创建及入队调用前写盘，保留 entry SHA、完整配置和任务 ID。重上电后使用同一 journal 恢复。创建或入队结果不明确时须根据该意图核对已登记任务。未知来源的同名 created 状态会阻塞。失败任务保留，数值项不会自动重跑。源、容器、任务名或已有收据不匹配时停止。

前 46 组通过收据写入 journal 下的 `verified46.json`。正式独立归并可通过 `join_final.join(..., fetch_registered=prepare_binding.fetch)` 从上述 reader 注册中直接读取原始报告及真实退出证明，随后运行冻结 checker。


## 冻结终检与索引发布

在 full-run 目录下，`python3 finish.py --journal JOURNAL` 从 `verified46.json` 编译正式终检入口、比对已登记任务并只读检查结果。`--enqueue-checker` 允许在四卡队列刷新通过且没有现有任务时提交一次独立 checker；入口从 46 个 reader 登记中读回原始报告和进程退出证明，调用原冻结 checker，并上传 46 份独立报告、summary、完整 stdout/stderr、实际返回码、回执映射及最终结果。

已完成的 checker 需外部客户端通过 ClearML 再次完整读回这 52 个注册件，并核验注册 SHA、完整覆盖、数据来源、报告与 ACK 映射、实际退出零和标签计数。默认仍不写索引。`python3 finish.py --journal JOURNAL --publish` 在同样核验通过后原子创建 `teacher2027-clearml-admission-20261125/teacher2027-qualified-index-46-of-46.json`。若已存在不同版本，保持原件并要求对账。

已核对当前工作区的 teacher2027 evidence 目录和 thesis/evidence，均没有既存的 teacher2027 合格索引。目标文件名沿用同一项目 teacher1337 的 `teacher1337-qualified-index-46-of-46.json` 命名。该文件仅覆盖本次 2027 原生产任务和数值验收。
