# RTX 5090 上 merged vehicle AMOTP 的跨平台核对

2027/0 ms 原正式回执的 AMOTP 为 0.5834955572384751，5090 回执为 0.5834955572384755。后者高 3 个 binary64 ULP。AMOTA 和 sAMOTA 精确一致。三组复跑的原生后端、输入摘要、逐阈值文本和整数统计均已核对。

## 首个参与指标的差异

第一个有效阈值的目标 recall 为 0.025，置信度打印为 0.936758。第一条匹配来自 KITTI 序列 0000、零基帧 2，GT ID 为 2，预测 ID 为 7。对同一组归档输入使用固定源码和各自运行时进行独立几何复算，两端的输入、旋转、角点、交集四边形顶点和交叠高度逐位相同。

| 阶段 | 原正式环境 | RTX 5090 worker |
|---|---:|---:|
| 交集四边形面积，平方米 | 7.105076566687712 | 7.105076566687703 |
| 3D IoU，binary64 十六进制 | `0x1.9deeffdea4ca1p-2` | `0x1.9deeffdea4c95p-2` |
| 匹配代价，binary64 十六进制 | `0x1.31088010ad9b0p-1` | `0x1.31088010ad9b6p-1` |
| 第一个阈值的 MOTP | `0x1.345d17a2bf9fbp-1` | `0x1.345d17a2bf9fdp-1` |

首个发生差异的库调用是 `scipy.spatial.ConvexHull(clipped_polygon).volume`。对二维点，返回量是面积。对同一批 binary64 顶点做有理数鞋带公式求积，再舍入至 binary64，面积为 7.105076566687704 平方米。这定位到凸包面积返回处，尚不能区分底层编译器、算术指令或库构建的具体影响。

作者实现先算交并体积和 IoU，再以 `c = 1 - IoU` 建立代价矩阵，对匹配累加 `1 - c`。每个阈值的 MOTP 为累计值除以 TP，AMOTP 为有效阈值 MOTP 的顺序和除以固定分母 40。首个阈值两端的 2,307 条匹配 ID 及顺序完全相同。在采样阈值之前用于生成阈值列表的初始遍历中，两端也在第一条匹配的凸包面积上出现了尾数差异。

## 正式跨平台验收口径

输入、固定源码、逐阈值摘要、计数、AMOTA 和 sAMOTA 均要求一致。AMOTP 必须有限，原生报告显示值一致，且全精度差值满足以下条件。令有效阈值数为 n，u = 2⁻⁵³，γ = (n+1)u / (1−(n+1)u)，两端 AMOTP 分别为 a、b，要求 |a−b| ≤ 2γ max(|a|, |b|)。这个尺度对应两个正数顺序求和与归一化过程，用作这三组复跑的核对界限。上游几何误差另用匹配级诊断检验。

2027/0 ms 的界限约为 4.66×10⁻¹⁵，实测为 3.33×10⁻¹⁶。验证器另行注入 10⁻¹² 偏差和非有限值，均予以拒绝。1337/200 ms 的 35 个阈值、2027/0 ms 的 35 个阈值、3407/200 ms 的 34 个阈值共 104 行原生摘要在各自两端逐字节一致。按该跨平台口径为 3/3，按三项原始浮点数精确相等为 2/3。

[独立口径验证器](validate_native_amotp_cross_platform.py) · [匹配级对照程序](compare_native_amotp_traces.py) · [两端几何探针](probe_native_amotp_geometry.py)

## 全精度重放结论

2027/0 ms 的 35 个有效阈值共比较 648,176 条匹配记录（跨阈值累计）。每一条的序列、帧、GT ID、预测 ID 和顺序均相同，35 组阈值的全精度置信度、目标 recall 和 TP 全部一致。28 个阈值的 MOTP 在 binary64 精度下有差异。对两份轨迹分别按作者顺序累加 35 个 MOTP 后除以 40，逐位得到原正式回执 0.5834955572384751 和 RTX 5090 回执 0.5834955572384755。两端完整诊断重放也分别精确复现了各自归档中的三项指标。

诊断过程中，原环境的临时目录链接曾导致原正式摘要被重新打开写入。已按原正式报告记载的 SHA-256 恢复该文件，在诊断重放结束后重新校验全部 32 个正式文件，通过 32/32。

[最终复核凭证](/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation/cohort3/5090-diagnostic/cross-platform-final.json) · [35 个阈值的全精度明细](/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation/cohort3/5090-diagnostic/full-precision-threshold-comparison.json)

2026-11-28 经用户授权，native-cross-platform-v1 已接入 collect_native_clearml.py 的正式收集入口。通过同一入口重新读回三组归档后生成来源汇合索引。
