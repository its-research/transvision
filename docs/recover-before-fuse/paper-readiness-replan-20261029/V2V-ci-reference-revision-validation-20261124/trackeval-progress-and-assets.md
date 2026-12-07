# V2V 辅助指标与基线资产核对

九组 HOTA/AssA/DetA/IDF1 使用已验收的原生 KITTI 预测与GT输入文本，保留全部帧和序列内身份。辅助指标沿用仓库 TrackEval 定义，HOTA 使用 BEV IoU 的 0.05–0.95 阈值，IDF1 使用0.5；按官方 combine_sequences 聚合。对应的原生AMOTA/AMOTP独立保留。适配直接使用camera x-z平面的旋转框，输入包绑定原正式报告的逐文件SHA-256。

两组任务按 [0,1,2,3] 和 [4,5,6,7,8] 分派，四进程/worker。先执行独立控制，再逐帧/逐序列输出step。相邻worker共享同一物理GPU组的八卡监听器不重复派发。

## 基线和消融资产

| 资产 | 当前发现 | 接续条件 |
|---|---|---|
| seed1337/2027/3407身份模型 | v2v-full-replay-inputs-20261011/bound-run-composition-20261021 中存在 checkpoint manifest，类型 persistent_forest_row_identity_checkpoint_v1 | pair基线要求配对模型训练凭证及权重，类型与现有forest模型不同，需要对应资产或训练流程 |
| 校准 | 模型记录 calibration SHA 946b4543a39f5edba953863ff854d69bc123c2418947350695533387d7f24697 | 尚未发现与当前pair入口匹配的 rbf_pair_calibration_v1 正式凭证 |
| 输入 | 当前九组原生预测文本已齐，可做辅助评价 | 基线需要检测级cache、embedding、运动与delivery schedule，最终预测不能提供这些中间输入 |
| M0–M4入口 | run_paper_pair_baselines.py、paper_pair_baselines.py支持learned-ci及M0–M4 | 要求100ms clean-link和同一配对模型；需要验证三档延迟适用性 |
| 单端历史消融 | run_source_ablation_v2.py绑定旧CACHE_SHA和SCHEDULE_SHA | 需重建当前V2V协议与源屏蔽绑定 |
| recovery-off | 存在历史full46任务 | 当前V2V九序列的对应输入/teacher/优先级回执尚未确认 |

当前已具备派发条件的是九组辅助评价。基线和消融仍需补齐上述具体绑定。整体完成时间暂无法可靠估计。辅助评价首个序列结束后用实际运行速度更新剩余时间。

进一步核对 ClearML 的132个V2V校准/配对/消融相关任务，发现完整 frozen calibration 归档任务 2cb7c3393af049f2a0a625c58c80c308，以及三个 existence calibration 任务 3519dda6db794e77ba982d2f8c7b97cd、4c5ad6c5528242d8affd1374f15ebae8、8ee5b932f69f4b7997f392d3f6b14c19。已读回前者manifest和seed1337 existence回执，类型分别是完整校准统计审计证据与目标存在概率校准。这些资产已有，当前缺的是与配对模型入口和当前输入匹配的具体绑定。回执中joint_probability_certificate为false。[资产内容](baseline-calibration-inspection.json) · [任务检索](trackeval-baseline-assets-query.json)

九组辅助评价现已完成9/9，两台worker的独立适配控制通过2/2。每组计算约40秒，实际范围见结果页，剩余计算时间为0。[九组结果](trackeval-nine-results.md)
