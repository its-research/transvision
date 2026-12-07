# V2V单元10：ClearML空闲四卡接续

用户指示：完成单元9来源汇合并更新总覆盖索引，继续在ClearML空闲四卡worker上推进单元10。

前置来源汇合已完成，正式[覆盖索引](../V2V-nine-qualified-units-coverage-20261110.json)为9/81、1,830事件、208,506因子行；单元10尚不计入合格覆盖。

范围固定为原执行清单unit_index10、seed1337、序列`testoutput_CAV_data_2022-03-15-10-29-43_3`、delay100000us、114事件、9,508因子行。原work-cap65536、语义atol/rtol1e-8、因子atol/rtol1e-4保持。

112准备根目录：`/home/lbin/rbf-V2V-unit10-static-candidate-preparation-20261110`。11成员候选包11,386,880字节，SHA `21ae9ddc926c7b59d16feb650bd4b93dfe783cf4af54a0ef8625ea6f731829e0`；生产入口SHA `97d8f02905185507a08934bae68102855116e9fc14d1067a4a3d3d1336f7b522`。仅变更单元范围与来源绑定，Linux反向AST检查、来源正例及5项拒绝检查通过。

单元10生产于14:04:25完成，独立验收于14:07自动接续并由前四卡执行。六项检查全部通过，14:22:40完成55份注册产物读回。已纳入[十单元覆盖索引](../V2V-ten-qualified-units-coverage-20261110.json)，累计10/81。

## 2026-11-10 12:00接续状态

包发布Task [`1501f86af246482bb96d9216bdc57ee3`](http://10.100.35.118:8080/projects/8b764cc64f514cf3bafabc4db763c038/experiments/1501f86af246482bb96d9216bdc57ee3/output/log) 已完成注册与完整SHA读回，见[发布收据](unit10-package-publication.json)。首次调度检查在创建预检Task和写入一次性标记之前因无空闲四卡而暂缓；没有消耗预检或生产次数。

11:57实时资源核对：前四卡运行Teacher1337 0008任务`5c26a913590b41f88e5088804de59f3e`，后四卡运行Teacher1337 0001任务`4c1df34213a244ccbe0d16c5325d6dcc`；八卡worker空闲，GPU4队列无积压。没有停止、修改或抢占这些任务。

12:00:05在112启动轻量准入接续器PID1539679，入口SHA `078ffef46a2412b4bdaedba9099566d0f96a5100f44de2a27adeab3146c12848`；3项路由正例、8项拒绝及三个父入口反向AST控制通过。见[启动记录](unit10-admission-controller-launch.json)、[检查结果](unit10-admission-controller-validation.json)和[最新实测快照](observation-current.json)。接续器等待授权四卡组空闲，随后一次来源预检→完整读回→绑定实测预检的科学入口→一次生产；生产提交后启动一次独立验收接续器，成功后完整收集注册报告。失败即停并保留证据，不自动重试。预检和生产未启动时，不能把候选包发布视为运行时或科学验收通过。

原始状态文件在112根目录的`unit10-admission-controller-current.json`；生产提交后另有`unit10-production-submission.json`、`unit10-chain-controller-current.json`及独立验收提交/读回文件。查看进度时沿这些原句柄继续，不重新启动接续器或重复提交。正式覆盖仅在完整独立验收及另行来源汇合后增加。
