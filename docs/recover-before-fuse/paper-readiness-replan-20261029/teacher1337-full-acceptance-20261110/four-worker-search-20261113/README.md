# 2026-11-13 A100 四卡迁移

用户授权：“按照2027一样，找一个空闲的四卡work进行”。

09:30 的 ClearML 全量快照显示 A100 GPU 0–3 空闲，GPU 4–7 持有 teacher2027 原任务 `ee2b5167a542488e91292b7c68c47b8c`；八卡 worker 没有任务，四卡及八卡队列均为空。5090 GPU 0–3 也是空闲候选。2080 Ti 两组均忙，V100 被八卡任务覆盖；3090 未据此获得隔离准入。

A100 合成准入 Task `8c96696d54c14d069f61acdf18dfe820` 在 GPU 0–3 完成。四卡实际 UUID/minor 符合，14 项拒绝控制、子进程继承和输出写入通过，12 个注册产物在 112 完整 SHA/EOF 读回通过。实际内核为 `7.0.0-31-generic`，本次未更改内核。缓存盘可用 9,687,958,380,544 字节。104 个可见 CPU affinity 不代表独占资源。

0008 新任务：[`040e23ddd22144c8861eee3abd110e53`](http://10.100.35.118:8080/projects/554cc570cfe54f82acbc0577e4f74212/experiments/040e23ddd22144c8861eee3abd110e53/output/log)。09:34 通过 ClearML 提交，实际 worker `10.100.34.18-A100:gpu0,1,2,3`，09:35:47 仍为 `in_progress`，原归档全量 SHA 流已读 4,832,133,120 / 50,298,166,260 字节。此时尚未完成来源流或数值验收。

迁移的 entry SHA 为 `775f8282d86dd8de71b9c212d0910afb5c0af41820d6025768167576a66e95be`。相对于既有 v4，只有 PROFILE 行改变，逆向恢复字节相等；下载修复、来源、容量、原六项数值检查和因子容差未改变。新 entry 的 Linux 合成生命周期检查验证实际退出 0、故意退出 23 的拒绝，以及完整输出归档。真实数值启动前仍执行 worker 内完整容量、来源、命名空间与隔离预检。

112 的原 0008 数值容器确认已退出 139、非 OOM，终态及全部现有文件元数据记录在新任务 plan 引用的 `prior-native-failure.json`。原失败文件和容器保留。本次迁移不证明 SIGSEGV 根因解决。新尝试只执行一次，无自动重试。

112 执行根目录：`/home/lbin/rbf-teacher1337-full-acceptance-20261110/0008-a100-migration-20261113`，控制器 `controller.py`。控制器仍核验历史 index24 完整闭环，并附加正式 index26 原 `checked_prior` 全引用检查。当前正式合格仍为 **26/46**，index26 SHA `cab4ec4da6a53b3c2a56f1491abaee8191f2527a46547b7f5fab25daad06f1b6`。

下一步观察当前 Task，禁止重复提交。完成后需为本次 A100 身份接续独立完整产物回读与 index27 汇合；旧 2080/5090 及 native 收集器不能不经绑定调整直接认领此次输出。0008 合格后再推进 0093。剩余序列没有本次批量入队。

本目录 `0008-a100-migration-small-evidence-20261113.tar` 保存准入与迁移脚本/小证据；`workers-initial.json` 和 `launched-status.json` 是当时实际 ClearML 快照。Mac 只做管理、代码编辑和字节传输，SHA 与合成执行均在 Linux 完成。
