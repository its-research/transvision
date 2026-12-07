# Recover Before Fuse：当前执行与发表证据计划

更新时间：2026-11-02 07:19，北京时间。本文只整理运营状态，不新增科学资格。原始范围以 /Users/lbin/.codex/attachments/fe7b3ffd-6692-4c11-8198-014dbd00c8f7/goal-objective.md 为准。历史记录保留各自时间，不能据其“未使用”“待批准”字段重复投递。

## 当前可核实的关键路径

| 路径 | 当前证据 | 下一道门槛 |
|---|---|---|
| teacher1337 | 完整17/46，2,228事件、1,755,866标签、54,627因子行。07:18在112原镜像通过未改动checked_prior，旧证据只读。 | 剩29序列；原全队列229,212因子行。单序列来源、六项数值及因子必须汇合后才能新增计数。 |
| 1337／0035 | 原容器ddc60b7d…仍运行，实际启动04:49:04；最后轨迹日志06:29:24为75/117。07:13五秒样本CPU增量5.01秒，仅证明CPU活动。 | 原终态exit0 → 完整产物SHA收集 → canonical原rank1来源与原六项、2,119因子行汇合 → 原checked_prior后写新索引。不以Running状态的ExitCode占位0判完成。 |
| teacher3407 | 3090整机任务18abed21…仍运行，平台启动10月29日22:26:57；69注册产物。15份局部目标报告通过来源检查，完整六项仍1/46。原五项46/46。 | 原45目标/轨迹任务终态、完整读回及46序列同库同源六项/因子汇合。局部报告不放行优先级训练。原因子总数223,355。 |
| 主森林2027 | 已具体授权一次完整命名空间修正版6291e528…；11月2日07:12:42由A100 GPU0–3接取，已通过资源、两份资产SHA及30份原文件物化。当前日志不足以确认事件计算计数。原失败fb8dc175…完整保存。 | 46序列、7,445事件、225,177因子行；复用6、独立重算40。资源/输入准入、子任务开始、完整终态、独立数值合格分开判定。当前合格仍6/46。 |
| V2V | 当前沿用合格计数5/81单元、0/9完整队列；不因准备工作增加计数。 | 失败单元5、单元6完整来源/运行环境/容量、其他单元、完整队列和独立正式指标。原姿态354帧刚体门槛未闭合，不能静默放宽。 |
| SparseCoop | 原GC24 CPU64批/384样本对照通过；后续八卡d7284993…失败并完整留证，未取得模型资格。 | 新堆释放候选133,120字节/16成员d97ca98d…，发布及一次CPU对照的具体请求待回复。真实Linux字节/布局/RNG合格后才考虑新的八卡候选与单独重跑授权；软件检查不证明OOM修复。 |

证据入口：

- 17序列索引：original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json。
- 当前旧索引只读预检：0035-first-single-pass-preparation-20261102/current17-checked-prior-preflight-v2-on112.json。
- 0035准备、启动身份和终态收集：0035-first-single-pass-preparation-20261102/。
- 活任务和授权：blanket-approved-remote-dispatch-20261101/next-authorized-actions-handoff.json 中 authoritative_current_status 及最新带时间记录；无日期旧字段不覆盖新记录。
- teacher3407局部索引：blanket-approved-remote-dispatch-20261101/reconciled-current-evidence/fifteen-partial-source-checked-target-index.json。
- SparseCoop候选：../SparseCoop-lossless-loader-candidate-20261029/fetch-heap-release-candidate-20261102/concrete-release-readiness-and-pending-approval.json。

## 接续执行顺序

1. 保留0035、3090 teacher及A100主森林活任务。只在出现新注册序列四件套或实际终态时调用相应单次收集器；完整SHA在112/合格远端执行。
2. 0035成功退出且完成留证后，按已经授权的串行步骤重新准入。0087单次数值完整对照、0010原7文件来源流式核验、0022暂存修复及0050首次完整验收保留各自范围、次数和前置条件；当前原112空闲条件尚未满足。0022失败不使所有其他序列自动失去资格，也不授权重试旧入口。
3. 现有0087对照只有局部证据：旧idle-wait方案结果一致但耗时未改善，不切换活teacher。新单次数值方案已授权，仍须实际对照后决定是否应用；共享负载耗时不作为正式I同资源结论。
4. SparseCoop新包仅在具体发布批准后上传并全SHA读回。ubuntu26-2物理整机及队列/资源/环境准入通过后才消耗一次CPU对照。旧八卡失败不自动重试，不降低batch、worker、预算或更换环境冒充原配置复现。
5. V2V历史来源暂存已有具体许可，但原112串行资源条件未满足；单元6生产次数未使用，旧900秒资源探针已过期。完整Linux独立评价路线与新鲜资源证据满足前，不投递生产。
6. 各种子／数据集／支持域的完整资格分别解锁后续训练，不等待所有无关路径，也不以空闲硬件为理由越过输入/teacher门槛。

## 完整A–K与论文验收

| 工作包 | 仍需证明的完整范围 | 可以推进的依赖与终点 |
|---|---|---|
| A 现有回放收口 | 所有主森林、Top1/K4、recovery-off适用种子和完整序列的来源、因子、状态、动作与输出，含失败结果 | 逐配置完整来源/SHA和独立数值汇总；不以单序列或平台completed代替整体验收。 |
| B 正式9D运动 | 因果速度、未知速度处理、初始状态、完整9×9协方差、yaw/交叉项/正定性和空帧；train-only选择 | 训练及official_test冻结缓存和独立重算；完整方法/比较方法消费一致的适用输入。 |
| C 最终身份模型 | 两数据集各三种子，匹配特征、跨端/真实时序监督、train内选择、完整checkpoint逐行前向 | 复用真正适用的既有模型；近似surrogate与精确joint-NLL/校准结论分开，披露train/test内容重叠。 |
| D teacher与学习式优先级 | 所有适用训练序列完整teacher目标/轨迹/因子，三种子优先级holdout选择、checkpoint和运行时 | teacher完整资格后训练；独立NumPy排序、实际展开轨迹、状态和完整成本分别通过。模型改进目标不冒充真实身份风险。 |
| E M0–M4诊断 | 13个逻辑配置，M0/M2/M3/M4各三种子、M1确定性对照；完整复现与原配对权重 | 原21序列/3,316帧范围及独立指标、错误持续链；保持M3 seed2027历史失败及具体修复门槛。 |
| F 精确模型与机制 | 合法身份历史/事件，Z、遗漏质量、前沿界、η、κ、同动作集regret、组件乘积、违反前提反例 | 证明恢复的是此前仅被前沿覆盖的支持并改变当前合法决策。0080局部几何/输出控制不替代完整身份或总体收益。 |
| G 两数据集主表 | SPD已见val car探索性；V2V官方test全部9序列merged vehicle；完整强单端/几何/learned+CI/JPDA/PKF/MHT/Top-K等比较 | 相同检测、embedding、运动模型、输入预算、评价协议，所有学习方法三种子和完整独立指标。 |
| H 恢复/计算消融 | recovery-off bound/teacher/learned、受限历史支持对应自己的teacher/优先级、无历史/固定/上界/学习展开 | 不移植unrestricted模型；分离恢复、历史、候选生成和计算分配的作用。 |
| I 同资源成本 | 原Top-K/MHT宽1/4/16/64、展开64/256/1024、动作1024/4096适用组合，train内选择冻结 | 全集真实测量；同硬件/线程/预热每配置至少3次隔离重复；报告完整内存/因子/前沿/状态/缓存/模型/重算及吞吐、p50/p95/p99/最大延迟。相同K不是同资源。 |
| J 公开原生复现 | CoopTrack、SparseCoop、Long-SCOPE、DMSTrack各自作者版本/权重/原生特征/split/类别/频率/ROI/环境 | 独立预测与指标；SparseCoop label-cleaned 2Hz单列；统一适配与原论文复现分开。Long-SCOPE缺资产如实列未完成，不填文献数字。 |
| K 统计与论文 | 完整三种子/序列、恢复事件、校准、质量界、正负案例及全部表图 | HOTA/AssA/DetA/IDF1/AMOTA/AMOTP/FP/FN/IDS/Frag，均值和样本标准差，固定1337、10,000次序列级配对cluster bootstrap；核对V2V原生AMOTP单位/方向。全部结论绑定来源和独立证据。 |

论文方法、机制表、两数据集主表、公开方法表、消融表、资源曲线、统计和可追溯案例均为必需；没有占位数值。若实验不支持恢复的独立收益，保留负结果并调整主张，不以“任务跑完”承诺发表或判定目标完成。整体ETA未知，按可验收里程碑分别报告。

## 持续执行边界

- Mac仅作文本编辑、轻量运营元数据、SDK调度和字节传输/保存；不运行SHA、AST/测试、压缩、模型、事件重算或指标计算。
- A100仅ClearML，不SSH。112不新增CPU/RAM/线程/affinity限制或GPU禁用。物理GPU交集和真实CPU/RAM/磁盘/环境准入保持，不抢占。
- 原语义ATOL/RTOL=1e-8、因子1e-4和各专项容差/输入/模型/预算不变。源数据、活任务、脏工作树和失败结果保留。
- 新失败不自动重试；已用/未用具体许可不混用，不因总目标推定新数据发布、跨机传输或重跑授权。不提交、推送、删除源数据或创建定时任务。
- 活任务时长以真实本次启动时间为依据，排队/初始化/传输/数值分列；CPU累计量不当墙钟，无可靠阶段时间写未知。

历史运营视图完整保存在 publication-readiness-plan-before-current-view-20261102T0719.md，仅作有日期历史，不覆盖本文当前状态。


## MHT合同补充核查（2026-11-02 07:27）

112静态源码/注册表核查发现，旧Linux MHT合同三个checkpoint摘要均不同于当前SPD最终模型登记值。只证明固定身份不一致，不据此推断实际权重数值不同，也不改旧合同或运行探针。旧结果须保留为历史；在作为当前G/I公平对照前，需要显式当前模型/缓存/日程/势函数与完整独立检查的合同，继续保留原Linux完整执行决策及I0训练内冻结门槛。来源：MHT-current-model-contract-gap-20261102.json。


MHT接口核查补充（2026-11-02 07:29）：112执行未改动原row_protocol函数和checkpoint加载器协议判断，三份当前checkpoint均被旧入口默认配置拒绝：旧入口car-first、当前checkpoint all-class top64且evaluation_class=car。未加载权重或运行模型。仅替换checkpoint SHA不能闭合此缺口；必须另行准备明确当前候选协议、当前模型/缓存/日程/冻结势和状态语义的完整入口与独立检查，不能放宽旧loader。证据：MHT-current-protocol-loader-gap-20261102.json。


MHT既有路线补充（2026-11-02 07:30）：已找到run_paper.py / paper_runtime.make_backend(method=mht)的现有all-class路线。112以原row_protocol及加载器协议判断核对，PaperForestTrackingConfig默认协议与三个当前checkpoint逐字段一致，三份均不触发协议拒绝；没有实例化后端或加载权重。故无需为此协议差异另写MHT后端，应复用该路线并补显式当前模型/逐种子缓存及日程/运行时合同、完整独立验收和原执行决策。此结果不覆盖source/weight/runtime/cache全准入，不意味着完整MHT或I同资源合格。旧car-first合同与拒绝条件保留。证据：MHT-existing-paper-route-protocol-only-20261102.json。
