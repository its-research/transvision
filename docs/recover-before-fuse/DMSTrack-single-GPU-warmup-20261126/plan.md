# DMSTrack 单 GPU 原生预热内存诊断

2026-11-26，用户授权推进单 GPU 原生推理预热内存诊断；teacher2027 保持停止。本目录为新诊断准备，不代表已完成预热、数值一致性或正式成本资格。Mac 仅读取记录、编辑和传输，不执行测试、SHA或科学计算。

最新状态以文末时间戳接续记录及对应收据为准；下方较早快照保留用于追溯，不代表实时状态。

## 当前执行节点（用户最新纠正）

2026-11-26用户明确告知“112已经不存在了”。112从本次及后续接续候选中移除，不再做直连、跳转、等待恢复或向112投递。历史记录内的112绝对路径、SHA及来源身份继续原样保留，仅作证据，不当作可访问的当前路径。

接续目标为216，工作区固定在data盘独立目录；远端负责计算、SHA、运行时和数值核验，Mac仅编辑、读取元数据及按授权传输。teacher2027保持停止，其他任务不停止或重启。两份观察源码的暂存和一次合成检查已获具体批准并完成；新的内部大文件迁移仍须按具体范围核对授权。

本轮新增检查：

- ClearML原GPU成功任务6c484a6eade04f2b9f920a026d78700c只登记630字节full-native-GPU-byte-readback-receipt；原CPU成功任务02eec562fc3b492ca8b336a07d18443e登记三份计划/收据/日志，没有完整环境包。这是对这两项任务的当前查询结果，不推断整个ClearML没有其他备份。
- 外置盘112-dependency-cache-preservation-20261028T0455的source-before.json清单未找到py37、python3.7、python-3.7或miniconda路径；清单声明未选择源码、模型或环境目录。
- ssh112-preservation-before-cleanup-20261022的release-plan及source-to-external-restore-map未发现相关环境映射。镜像备份不能覆盖原先额外挂载的宿主Python前缀。

已从官方包恢复原解释器字节，完整原环境仍未合格。继续从存续备份及原公共包来源恢复并对照库与输入SHA；依赖的配方版本不等于原宿主已安装版本的完整证明。重建环境须单独验证原原生输出一致性，不能直接沿用“原环境已合格”的标签或记入正式成本。

## 历史资源观测（需在216启动前刷新）

北京时间12:14–12:18，216 SSH恢复。RTX3060 UUID GPU-5eb349c7-a7bc-3189-d3be-6677ed620e35，12,288 MiB，GPU利用率0%，总显存363 MiB；计算进程查询仅桌面ptyxis 132 MiB。这是共享桌面资源候选，不是独占性能测量资格。data盘 /dev/sda2 的 /run/media/lbin/data 可用1,193,634,004,992字节；MemAvailable 30,741,766,144字节。这是采样值，启动前必须刷新。

216 定向目录查找没有发现原DMSTrack或py37环境，只有teacher2027存储目录；无docker，存在bwrap。112直连返回Network is unreachable，经216跳转返回No route to host。ClearML两地址HTTP响应，认证读取workers成功；3090队列显示空闲，A100/ubuntu26-2/5090有实际关联任务，未创建或投递诊断Task。

## 原失败及冻结边界

原记录：`../DMSTrack-cost-112-20261008T044758160000Z/independent-resource-trigger-audit-current.json`。
预热69样本触及cgroup 6,442,450,944字节门槛，oom=0、oom_kill=0，最后GPU驻留约3.05GB。不是已证实的GPU OOM。最后anon/file比例不是峰值组成；源码已有no_grad，不能据此加入缓存清理或改loss。

保留作者commit d3b9949499c8e68ea33060873bd1cb95b6d4d323、原9序列1993帧、两份原权重、原特征/GT边界、全部原参数及专项验收标准。原GPU环境为Python3.7.16/Torch1.12.0+cu113/torchvision0.13.0+cu113/NumPy1.21.6，不使用216的teacher运行时替代。

原Python二进制SHA为86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f；现有恢复脚本依赖112原/home/lbin/miniconda3/envs/py37。已找到离线Torch wheel、模型、特征及原源码归档，但尚未找到并验证完整可迁移的原Python前缀及全部依赖。原CoopTrack镜像备份不自动等于DMSTrack完整运行时。

## 已准备的观察代码

`memory_observer.py`：Linux侧周期及阶段采样，记录进程RSS/PSS、生命周期峰值RSS、明确映射的cgroup memory.stat/current/peak/events，以及已初始化CUDA的allocator计数。cgroup不映射时报告未知，不当作无限配额或进程独占记账。CUDA allocator不当作全部GPU驻留，不声称获得Torch CPU逐分配归因。

模型反序列化与numpy特征读取钩子原样传递参数、返回对象和异常，不保存张量/数组引用。逐帧及tracking-core观察接口可接入既有`native_cost_timing.execute_author_source`，完整AST还原检查仍需保留。模型完整SHA验证阶段还需独立标记，避免把验证器CPU临时副本归因于模型。

`check_memory_observer.py`：8项合成控制，覆盖单位、未知cgroup、匿名/文件分类、加载透明性、异常传播、阶段顺序、第三方替换拒绝、采样线程退出。216于北京时间12:58通过全部8项，退出码0。执行解释器是216的Python3.14，另已通过Python3.7语法解析；这不替代原Python3.7运行时加载准入。完整日志与收据已由216反向核对Mac收到字节的SHA，见`216-controls-readback/Mac-readback-verification.json`。

## 启动顺序及未完成门槛

1. 在远端执行小文件SHA、Python3.7语法及合成控制，保留完整输出和终态；未通过不自动重试。
2. 获取可按原字节恢复的Python及完整依赖来源。若迁移到216，按既有具体跨机数据范围授权约定先形成路径、大小、原SHA的完整清单；未齐不传大文件。
3. 恢复原冻结运行时/输入，远端全SHA和运行时加载检查；核对单GPU实际占用及共享桌面边界、原参数、完整产物容量和来源只读保护。
4. 完成仅warmup的总入口与独立收集器集成；明确诊断资源合同，不能沿用旧6GiB内存合同却声称无上限，亦不能解除门槛后记作正式同资源合格。不得新增清缓存、删loss、缩帧或改batch。
5. 单次完整1993帧预热，阶段计数、周期进程/物理GPU观测、最终终态和异常全部保存；诊断开销下的时间不作正式性能结论。
6. 全部产物远端完整SHA及逐帧覆盖；按原标准与既有合格输出独立比较。正式三次资源配对仍单列未完成，不因本诊断而完成。

不停止、重启或修改其他现有任务；不自动重试失败；不重新启动teacher2027。

## 恢复依赖的进一步核对

原冻结宿主启动器`run_owned_DMSTrack_full_original_GPU_host_final_guard_20261007T0647.py`第61行将`original_Python_prefix`和`original_CPU_root`从宿主只读挂入容器，证明原Python前缀并不由CoopTrack镜像身份单独覆盖。单独迁移8.19GB镜像不能填补该缺口，不因此启动大文件迁移。

已定位的公共离线轮子包括Torch1.12.0+cu113（1,837,658,577字节）和torchvision0.13.0+cu113。Torch本轮在216下载并通过原整包SHA，逐成员检查尚未完成。旧CPU环境锁中的Torch/torchvision是+cpu，GPU版本由独立CUDA113覆盖路径提供，恢复时必须按原两层来源核验，不能把CPU锁直接称为GPU运行时合格。

## 2026-11-26 北京时间13:28接续记录

- 两份观察源码（7,177+3,850字节）暂存、SHA、语法与8项合成控制完成。真实预热尚未启动。
- 原Python3.7.16官方包48,726,514字节全SHA通过。首次错误地将未安装二进制与原已安装SHA比较，失败保留。用户单独批准的前缀修复于13:07执行成功：按包声明恢复原前缀后，解释器SHA为`86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f`，与原登记相同；完整文件清单已保存，解释器尚未执行。
- 基础库首轮8/12已通过官方整包SHA和安全解包；Tk官方元数据读取超时，之后3包未尝试。失败与Python修复结果完整SHA读回见`restoration-and-failure-readback.json`。
- 原Torch整包SHA通过，首次成员检查错误地将354个空目录计入原9,615个文件，导致检查失败。只读目录分析确认文件数吻合；尚不等于逐成员通过。失败完整SHA读回见`cuda-wheel-failure-readback.json`。
- 用户已批准两项最小修正各一次：基础库复用8包、重试Tk并首次处理剩余3包；轮子读取器按文件/目录分别检查，6项控制通过后复用原Torch做完整RECORD/SHA，再首次下载并核验原torchvision。新来源两文件6075和10699字节，在216完整传输SHA及语法均通过，见`two-restoration-source-controls.json`。两条首次SSH执行连接在建立前超时；只读证实无启动收据或输出后，使用一次新连接于13:29:52实际启动，两项于13:30:13及13:30:15均exit0。
- 12份配方基础库恢复完成；Torch和torchvision全部9,775个文件RECORD/SHA及6项读取器控制通过。10份原报告/日志/全成员清单合并为2,333,814字节证据，由216核验Mac收到的完整字节SHA，见`environment-recovery-collection-v2-Mac-readback.json`。
- 本轮不启动teacher2027，不停止或重启其他任务，不在Mac执行SHA、测试或科学计算。环境成功不等于原生预热或正式资源成本合格。

## 2026-11-26 北京时间13:41环境接续

13:31原Python3.7.16成功导入SSL、SQLite、压缩和FFI模块，子进程exit0；新增后置检查误要求原静态链接的_bz2另载libbz2.so而失败。六份失败证据已完整SHA读回，见`python37-runtime-load-first-failure-readback.json`。只读ELF证实原_bz2唯一NEEDED是libc.so.6。

用户批准6,922字节后置修正版一次；13:35:16–13:35:23执行通过。它复用原成功加载报告，不重复启动解释器，逐字节对照官方Python包中的_bz2模块及6份实际动态库的原包成员。五份完整报告/日志读回SHA通过，见`python37-library-postcheck-v2-Mac-readback.json`。这仅关闭基础解释器及核心加载来源门槛。

216按原清单SHA `f50729a5e8996dd7eda4c1780005e945a0a3b481d255ac6a2367ea5267fe7eb8`查询88项固定依赖：86项PyPI精确版本元数据可用，另外2项为原CPU Torch/torchvision专用源。13:38开始在data盘`frozen-pip-environment-restoration-v1/native-CPU-site`首次恢复，启用网络重试次数0，独立保存日志、下载来源和终态。构建工具单列，不能作为冻结运行时额外依赖。后续须核对完整88版本与pip check，再接入已验CUDA113覆盖层并核验导入来源；尚未开始模型或预热。

13:42:25–13:42:58，独立新目录`cuda113-overlay-restoration-v1/site-packages`完成原9,775文件、3,516,451,369字节恢复和二次完整文件SHA核对。原轮子均保留，未导入Torch或调用GPU。全恢复文件清单SHA为`9aca7202dfc22da2e6b4a9749a4f0485dd0df2928e32985fa23268f111877811`。

用户已批准`216-input-transfer-plan.json`所列8份文件（7,765,283,350字节）分阶段迁入216并完整核验一次。授权条件为环境及data盘容量先通过；当前未开始输入传输，不消耗次数。先接收4份小清单并交叉核对原字段、解压容量和参考覆盖，再处理4份大载荷。单次接收必须保留失败和原件；不得因下载慢跳过环境门槛。新计算入口及完整独立收集仍须集成，现有记录不代表原生预热开始。

13:47依赖恢复日志继续前进，原CPU Torch 189,098,048字节和torchvision 13,460,383字节已下载到本次临时目录，后续PyPI包依次下载。此时尚未完成安装与88版本/pip check；多个包观测下载速度约45–105KB/s，不将网络传输当作模型计算，不据此给出完整预热完成时间。

## 2026-11-26 北京时间14:51有界核验与接续点

- Python基础库后置修正版、CUDA轮子及9,775文件恢复均通过。CUDA恢复及依赖元数据的1,859,014字节证据于14:48由216完整核对Mac读回字节SHA，见`cuda-overlay-and-pip-source-Mac-readback-v1.json`。不把CUDA文件恢复等同Torch/GPU加载准入。
- 原88项依赖的首次恢复仍在运行，远端pip PID为35485，主控制SSH执行会话为91007；不得重新执行同一安装入口。根目录为`/run/media/lbin/data/recover-before-fuse/DMSTrack-warmup-memory-20261126/frozen-pip-environment-restoration-v1`，以`result.json`和`pip-install.log`为终态/阶段证据。网络及SSH新连接间歇超时，已有任务未停止或重启。
- 14:51:14–14:51:19实测同inode的Open3D 0.16.0临时轮子由187,535,360增至188,098,560字节，5秒增加563,200字节。原包约422.4MB；这是实际传输进度，尚未完整SHA通过。日志上一行14:05开始该包，不把暂未换行误判为停滞。本次环境恢复墙钟4,366.728秒（约1小时12分47秒），尚无终态；整体完成时间未知。
- `latest-216-environment-status.json`与`latest-216-open3d-transfer.json`记录本轮实时证据。原输入8文件传输和GPU预热均未开始；不得在环境不完整时触发条件授权。
- 接续：先只读获取原安装终态。成功后核对全部88版本与pip check、原CUDA覆盖层导入和真实资源；再执行已批准的8文件分阶段接收及容量/来源/全部成员校验，完成warmup独立入口与收集器的接入和必要软件检查，最后执行已授权的单GPU完整预热。失败只留证，不自动重试；teacher2027保持停止，112不再使用。

## 2026-11-26 北京时间15:10接续

- 15:07:54实测Open3D临时文件275,537,920字节，5秒增加296,960字节；原pip PID35485仍在运行，尚无result.json。本次恢复自13:38:32开始，已运行5,361秒，CPU累计177.49秒（5秒增量0.16秒）。这是下载阶段，不是模型计算或88项安装通过。
- 用户批准7份源码49,399字节暂存及一次合成检查。15:09:29在216完成两次源字节流SHA一致性、原Python3.7语法及11+12共23项控制，exit0。复用已验memory_observer，不导入Torch、不运行真实输入。14成员完整证据归档18,117字节已于15:10:33由216反向核验Mac收到的完整SHA，见warmup-integration-controls-v1-Mac-readback.json；不等于真实预热或完整输出合格。
- 原资源合同的小型独立新unit检查于15:09:59通过：memory.max=6,442,450,944，swap=0，cpu.max=200000/100000，pids.max=128；仅作用于本次新建且自然退出的合成进程，未改变现有任务。完整预热还需实际输入只读隔离、GPU加载、自己的物理GPU监控和新鲜容量准入。
- 8份原输入仍未开始传输；88项安装终态、完整版本/pip check及CUDA加载是其前置。teacher2027保持停止，Mac仅编辑、读取元数据和转发字节。

## 2026-11-26 北京时间15:16最新核验

- Open3D原0.16.0轮子期望422,442,565字节，15:16:04已到311,070,720字节（73.64%），同inode在5秒内增加358,400字节；自15:07:54平均约72,505字节/秒，仅该包剩余约25.6分钟。完整SHA尚未通过，不能把这个估算当作环境或预热总完成时间。
- 首次88项安装PID35485仍活跃，没有result.json；自13:38:32墙钟5,851.41秒（1小时37分31秒），CPU累计193.13秒。42份已下载公共包按冻结的官方元数据完成整包SHA；另两份CPU Torch轮子不属于PyPI索引，本轮不将其计入这42份。安装、88版本及pip check尚未合格。
- 15:11:52只读根与网络隔离检查通过：原小文件写入被EROFS拒绝、字节未变；新子进程网络命名空间不同，外部连接返回ENETUNREACH；仅自己的输出目录可写。不使用真实输入、模型或GPU。
- data盘可用1,186,611,867,648字节。资源/隔离/42包SHA及本轮进度的16成员证据归档6,897字节，于15:16:39经216完整核验Mac收到字节SHA，见admission-progress-evidence-20261126T0716-Mac-readback.json。
- 本轮新增加的23项控制及隔离检查均成功，无失败重跑。8份原输入、CUDA运行时加载及1993帧预热尚未启动；条件许可仍未消耗。下步仍为原安装终态→88版本和依赖检查→CUDA及新鲜资源/完整容量→8份输入传输/全SHA与成员→完整运行总控及物理GPU监控接入→已授权预热及独立输出读回。不得因小型准入通过而跳过这些门槛。

## 2026-11-26 北京时间15:40接续

- Open3D0.16.0已完整下载，15:39:16–15:39:20在216核验422,442,565字节整包SHA为ed00668bd6a976a5c2a4c84a610a3bd70ffe86f4c09a395249c29e26deadcaec，与原官方元数据一致。479份文件、解压总计1,224,325,316字节的RECORD/大小/逐文件SHA全部通过；没有执行包代码。4成员证据归档26,144字节于15:40:35完整反向SHA读回，见Open3D-and-progress-evidence-v1-Mac-readback.json。
- 原CPU Torch和torchvision已分别核对PyTorch官方HTTPS索引链接的整包SHA。两包为189,098,048及13,460,383字节；不等于CUDA覆盖层已经导入或全部88项已安装。
- 用户批准两份物理资源观察源码（10,768+4,532字节）暂存及一次合成检查。15:37:23完成双流/磁盘SHA、原Python3.7语法及13项合成控制，exit0。代码没有停止、重启或发信号功能；测试不访问真实进程或GPU，尚未对真实预热进程采样。11成员源码/报告/CPU轮子官方来源证据于15:38:02完整SHA读回，见host-monitor-and-CPU-wheels-evidence-v1-Mac-readback.json。
- 15:40:10原pip PID35485仍运行且无终态；开始下载OpenCV4.5.1.48（约50.4MB），实测4,864,000字节。本次88项恢复已运行7,297.86秒（2小时1分38秒），完整安装和CUDA加载仍待完成；不能只因Open3D通过便开始原8文件传输。
- data盘当时可用1,186,378,256,384字节。保持原输入、原预算和容差、teacher2027停止；无现有任务被停止或重启，无失败重试，无Mac实验计算。接续仍须完成完整环境准入、8文件输入/展开容量与来源核验，以及预热总控与已验观察器的集成，才能消耗已授权预热次数。

## 2026-11-26 北京时间15:58接续

- 用户批准的总控两文件18,332＋7,796字节于15:49:50在216完成双流与磁盘SHA、原Python3.7语法及20项合成控制，全部exit0。静态对照原启动器随后发现缺少三项原线程环境变量、128MiB `/tmp`及明确导入路径顺序；保留这个已测版本，未用于真实预热，不把合成通过视为完整启动资格。
- 用户另行批准原运行合同对齐版两文件19,186＋8,777字节及22项合成检查一次。15:57:35在216新目录`warmup-supervisor-resource-alignment-v2`执行通过；总控SHA为`d909c1a3f5d96c86ac49937cc373c94b49d785a3034a010092bf6ae24c57140d`，测试SHA为`004cb9430f6b7332a860b5c01db9a6e833019532f643aa26a3e6b8c03a230714`。保持OMP/MKL/OpenBLAS各2线程、原128MiB tmpfs、原导入路径顺序及已验解释器/动态库绑定；复用原物理观察器。测试没有创建或停止服务、没有调用GPU/模型。
- 对齐版8成员完整证据12,124字节于15:58:29由216反向完整核验Mac收到字节SHA为`46eb7cc9460c766048a8be125bdaf9dcd4986ce81b73a2cf15f68826a41c0eb6`，见`warmup-supervisor-resource-alignment-v2-evidence-Mac-readback.json`。前版总控及OpenCV/packaging的12成员证据18,231字节也已完整SHA读回，见`supervisor-and-post-Open3D-evidence-v1-Mac-readback.json`。
- OpenCV4.5.1.48的50,424,355字节整包及74文件RECORD/SHA，packaging24.0的53,488字节整包及21文件RECORD/SHA于15:50:44在216通过。它们是下载来源合格，不代表全部88项已经安装。
- 15:58:11–15:58:16原pip PID35485仍在下载scikit-image0.19.3；同inode文件由3,512,320增至3,921,920字节，5秒增量409,600字节。CPU累计276.45秒，5秒增量0.17秒；本次恢复自13:38:32起墙钟8,383.782秒（2小时19分44秒），尚无`result.json`。data盘可用1,186,192,023,552字节。当前证据在`latest-216-environment-status.json`；完整环境及预热完成时间仍未知。
- 下一可执行顺序不变：原安装成功终态→88版本与pip check→原CUDA覆盖层加载/来源及资源检查→已授权8文件分阶段迁入、完整SHA和全部成员/展开容量核验→实际总控、输入和独立收集器绑定→已授权1993帧单GPU预热。8文件传输及预热次数均未使用；teacher2027保持停止，无Mac计算，无现有任务停启，无失败自动重试。

## 2026-11-26 北京时间16:08接续

- 本轮在216对后续新增下载的22个包完成冻结版本元数据绑定、官方整包SHA以及全部16,514个wheel成员RECORD/大小/SHA核验；包括pandas、Pillow、plotly和scikit-image。没有重复安装、导入包或调用模型/GPU。24成员证据归档762,772字节已完整反向SHA读回，SHA为`144d3211ccba710c59d0be748cf812ac6c6ed191f52011e646e387acfbed3aca`，见`additional-downloaded-package-audit-20261126T0805-Mac-readback.json`。原成功来源检查不冒充全部88项安装或加载成功。
- 8份已批准输入的现有路径和文件大小再次核对一致，共7,765,283,350字节；尚未执行传输、模型或输入正文SHA。Mac仅查询目录项大小，没有计算文件SHA。
- 16:08:08实测原安装仍无`result.json`。scikit-learn和scikit-video已下载完，正在下载SciPy1.7.3：同inode文件5秒从14,755,840增至15,134,720字节，期望38,121,069字节，实测约75,727字节/秒。按这5秒速度仅该包尚需约5.1分钟；不据此预测整个环境或预热完成时间。本次原环境恢复墙钟8,975.882秒（2小时29分36秒）。最新小记录同步到`latest-216-environment-status.json`。
- 原环境成功终态、完整88版本及pip check尚未满足，因此CUDA加载和8文件条件传输暂未放行。后续许可继续有效，无需重复请求；保持原输入/预算/验收标准，teacher2027停止，其他任务和原安装均未停止、重启或修改，未自动重试失败。

## 2026-11-26 北京时间16:25环境完成与CUDA准入失败

- 原88项安装于16:14:00成功退出，精确冻结版本88/88匹配，`pip check`输出`No broken requirements found.`。实际恢复从13:38:32到16:14:00，耗时约2小时35分28秒。构建用wheel0.42.0未混入冻结运行时。
- 16:19:12–16:19:26在216独立核验全部88份留存官方包字节/原SHA、35,620份CPU安装文件RECORD与155项pip target数据/脚本迁移路径，以及CUDA覆盖层全部9,775文件。没有缺失、额外、重复或未绑定文件。CPU安装清单SHA为`8dcfe3ce652395ba198fb077e7581536da814dcccc4ccb4f14d29c7eb5adea45`，CUDA清单SHA为`46238f874473510b553b916be259d7a7e7d511e7189204b152214a72d50e4f8f`；见`installed-runtime-source-admission-v1-result.json`。
- 首次原运行时/CUDA加载准入于16:21:00执行，在导入Torch时失败：`libtorch_cpu.so: cannot enable executable stack as shared object requires: Invalid argument`。该新unit已自行退出，runtime268ms、CPU232ms、内存峰值31.9M；不是原6GiB内存触发，尚未执行CUDA算术或模型。原安装没有重启，teacher2027和其他已有任务未被修改。
- 只读ELF/运行时分析：216为Ubuntu26.04.1，glibc2.43；原SHA一致的libtorch_cpu.so为GNU_STACK RWE，原Python3.7二进制为GNU_STACK RW。现象与glibc当前动态加载规则一致。官方说明：https://www.sourceware.org/glibc/manual/latest/html_node/Dynamic-Linking-Tunables.html。没有清除原ELF标志、修改库字节或升级Torch。
- 已在216准备`runtime-execstack-compatibility-candidate-v2`，仅将命令换到新unit/新输出目录，增加新进程环境`GLIBC_TUNABLES=glibc.rtld.execstack=2`。命令6,594字节、SHA`6f2734e03a97323bd3cb0f570e5c64d279c74f3d0fc69da9e2d394a60d36a792`；原子检查代码逐字节不变，命令反向替换完全还原。此参数会让该新进程的栈可执行，需要明确许可；当前未执行，不修改宿主或现有进程策略，不授权模型或真实预热。准备记录见`runtime-execstack-compatibility-candidate-v2-preparation.json`。
- 安装、完整来源、首次失败和候选的24成员证据已在216逐成员/整包SHA核验并送回Mac；2,440,428字节，SHA`cbdb4bb711d987408e34b85b2c25c6f1bb523dd723fa96ab72e64ce3c48b87a2`。Mac收到字节的216反向完整SHA读回仍以`complete-environment-and-CUDA-first-failure-20261126T0825-Mac-readback.json`成功收据为准。
- 当前8文件迁入和真实预热均未开始，原条件授权次数未使用；运行时新失败不自动重试。不在Mac计算、不停止或重启现有任务，teacher2027保持停止。

## 2026-11-26 北京时间16:46兼容准入与输入接续

- 用户批准的运行时兼容检查于16:28:15–16:28:21成功结束。原Python3.7.16、Torch1.12.0+cu113、torchvision0.13.0+cu113、NumPy1.21.6、CUDA11.3及必要导入通过，原小型CUDA精确检查通过；未加载模型。新进程使用`GLIBC_TUNABLES=glibc.rtld.execstack=2`，未改变原库字节、宿主或已有进程策略。七成员证据10,556字节已由216反向核验Mac收到字节，完整SHA为`afa1ec6275649c147000056598dc8188dc42d19091953452250fa6443e976b9b`。这不等于原生输出或正式同资源资格。
- 用户最新批准“批准两文件检查及条件兼容使用”已执行一次：16:38:50–16:39:06，19,613字节总控与9,670字节测试在216完成双流/落盘SHA、Python3.7语法和25项合成控制。总控SHA为`8f44fddb8109fa7f360f72c39054000b1848538f511ad33397fb978892447579`，测试SHA为`1d96b30caa847534f0d74c7eb768ed90d3b09b55379beb9b52ba38cf517bc98c`。兼容参数严格限定于原已授权的一次新预热进程；原2核/6GiB/6小时、只读/断网和科学标准不变。没有创建或停止服务，没有调用模型/GPU。七成员证据12,123字节于16:43:09完成Mac字节反向SHA核验，见`warmup-supervisor-execstack-binding-v3-evidence-Mac-readback.json`。
- 原四份来源/输出元数据于16:29接收，双流及落盘完整SHA通过。16:32来源、参考覆盖与保存容量检查通过：9序列/1993帧、9696源码项和41895特征项；容量要求102,380,829,873字节，当时data盘可用1,184,030,789,632字节。
- 四份大载荷的唯一传输尝试于16:33:52开始，执行会话27213。远端`original-inputs-stage-v1/payload-progress.json`为进度，`payload-result.json`为终态；不得重复提交、重启或将进度文件当作完整验收。Mac仅stat/cat/SSH转发字节，216计算接收SHA、落盘后全SHA及精确EOF。16:46:11已接收837,985,222/7,754,416,961字节，正在接收第一份权重296,747,008/444,524,735字节；大载荷1/4完整SHA通过，加已验元数据共5/8文件。此数值为快照，后续必须刷新。
- 首个源码归档541,238,214字节于16:41:54完成双重完整SHA，原SHA`7d5e029a37419ffa41eb6b658e890cbfa96980a4d15ecd32a111f6fceecb154b`。16:45:16–16:45:23在216新目录完成全部9876归档成员、9696原冻结源文件与原commit核验；4个原符号链接按字节保留且未跟随外部目标，25个Git元数据文件由原整包绑定。成员清单SHA`bc38b2081a266c4811b92cf3da41d2f22a5f0e89e9e789d7a6b3c9a0368c7605`。未执行作者代码或模型。
- 16:44在216将成功运行时的精确命令环境与原报告绑定为新只读派生证据，原报告不修改；同时复制并逐SHA核对8份既有合格执行/收集源码。派生运行时收据SHA`281fddceae5c26b495851a4068468473c26fa1597591c793d131a8ee9735f211`，执行源码清单SHA`0f62ed21d4a8aec8aa00e9cf0bdbe08a8ead022bc5c3e0e0a4db38aa6f40b871`。这是集成准备，不是预热启动。
- 上述元数据准入、完整源码成员及运行时绑定的20成员证据归档496,427字节已保存到外置盘，并由216核验Mac收到的完整字节SHA：`3cb77c639300d9d33131260d377df6f654a8d10c8af03d1fdb8ca453106d7880`。见`warmup-input-and-runtime-binding-20261126T0847-Mac-readback.json`；它不包含仍在传输中的权重和特征验收结论。
- 余下门槛：两份权重及特征ZIP接收终态/精确EOF、Mac原文件前后稳定性、完整特征成员与41895文件SHA、搬迁后的原输入路径和全文件清单绑定、启动前新鲜CPU/RAM/GPU/磁盘及只读隔离检查。全部通过才可消耗原一次预热许可；预热总完成时间未知。teacher2027保持停止，没有停止或重启其他任务，没有失败自动重试。
