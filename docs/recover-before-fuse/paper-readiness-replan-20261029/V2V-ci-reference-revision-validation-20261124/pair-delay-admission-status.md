# V2V 配对基线准入进展

已定位三种子检测级缓存，每种子官方test缓存含3986个源帧，并恢复原构建命令中的calibration和receipt路径与SHA绑定。原生校准来自train两组序列，三种子分别有真实slope/intercept；其结构是单vehicle类别存在概率校准。配对入口目前要求sides/car,bicycle,pedestrian结构，因此需要显式的native vehicle适配，不能通过改名满足。

现有三种子checkpoint是persistent_forest_row_identity_checkpoint_v1。仓库中rbf_pair_checkpoint_v1的构建用例仅见测试，未发现已验收的V2V配对训练产物。正式learned-ci及M0/M2/M3/M4需实际训练配对模型并生成来源凭证。M1没有配对模型依赖，可先完成native校准及单端起始事件适配。

三档调度结构逐种子相同。0和100ms有1993个双端事件；200ms有1984个双端事件及9个单端起始事件。原pair入口要求每个事件恰有双端输入，因而200ms需要处理序列起始单端事件，并验证后续迟到源帧按到达时刻消费。

独立九组元数据与延迟准入任务6b9cc4e4a7874d71aac53f222fadf5ed，四进程，RTX5090 0–3。该任务核对manifest与schedule SHA、逐源帧metadata SHA、delivery frame SHA、校准一致性与deadline；完整NPZ数组SHA及正式模型回放尚未完成。

[原生资产绑定](pair-native-asset-bindings.json) · [准入任务](pair-delay-dispatch.json)

独立准入任务已完成9/9并读回工件SHA-256。三种子各档结果一致，全部交付记录均不晚于decision_us，缓存元数据与调度来源绑定通过。200ms的九个单端起始事件需新增适配后重验；这次结果不构成pair模型或完整预测验收。正式基线/消融尚未启动，待补native校准适配、M1单端起始支持和配对模型训练。整体ETA暂无可靠依据。[独立结果](pair-delay-admission-result.json)
