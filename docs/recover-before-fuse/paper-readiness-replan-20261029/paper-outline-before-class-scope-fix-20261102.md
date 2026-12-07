# 论文组织、主表与图示设计

状态：研究稿组织稿。题目、方法贡献和摘要中的实证结论，在
[实验合同](experiments.md)完成前不得转换为投稿级性能声明。

## 1. 论文叙事

**工作题目：Recover Before Fuse: Recoverable Identity Hypotheses for Cooperative 3D Tracking**

引言围绕一个问题展开：跨端观测能够改善位置估计，却未必改善身份连续性。
现有工程消融确实观察到二者方向不同，但还没有隔离其原因。本文拟先用受控干预区分
关联、连续状态融合与节点分数耦合，再研究在后续证据能够消歧时，保留可恢复身份结构
是否比永久剪枝更有价值。

核心难点不是一般意义上的「有不确定性」，而是**当前低质量身份分支可能在未来合法
证据下成为主要分支，而已丢弃的信息无法仅从平均状态恢复**。方法必须同时考虑
未来恢复能力、当前动作合法性和资源成本，而不能靠无限保留分支解决组合爆炸。

本文不主张首次使用 MHT、unmatched、图网络、延迟决策或 CI；也不把基础概率分解
重新包装成原创理论。贡献是否成立，取决于新表示与计算策略相对同资源强基线的
独立效果，尤其不能仅胜过当前存在缺陷的后端。

## 2. 摘要占位稿

> 协同三维跟踪需要在跨端观测不完整且身份对应存在歧义时保持轨迹连续。本文研究
> 一类潜在失效：当前概率较小的身份分支被永久压缩后，后续本可消除歧义的证据无法
> 恢复该分支。通过 [机制诊断结果待填]，我们区分这一现象与检测质量、连续状态融合及
> 节点分数耦合的影响。我们提出一种可恢复局部身份假设表示，在显式维护高价值分支的
> 同时，保存未展开分支的因子与约束，并根据决策相关歧义分配推断计算。分析给出了
> 后续证据对遗漏质量的放大关系、同动作空间内的截断决策风险界，以及正势匹配模型的
> 可计算质量上界。上述保证限定于明确的候选模型及近似条件。在 V2X-Seq-SPD 与
> V2V4Real 的 car 跟踪实验中，[完整方法相对强单端和同资源多假设基线的结果待填]。
> [恢复机制独立消融、资源成本及失败条件待填]。

摘要不得预填提升百分比、实时帧率、双数据集完成或 SOTA。若关键机制和实证判据
不成立，修改研究结论，而不是删去不利基线或换用另一个 validation 阈值。

## 3. 正文结构与贡献—证据映射

| 正文部分 | 核心内容 | 必需证据 |
|---|---|---|
| 1 Introduction | 定位改善与身份保持的分离；当前证据及因果缺口 | 既有来源消融只作为动机，不作新方法结果 |
| 2 Related Work | 协同关联、MHT/JPDA、学习 ranked assignment、可恢复压缩 | 文献差异矩阵；不以模块名称判断新颖性 |
| 3 Problem and Analysis | 因果信息集、共同动作空间、遗漏放大与风险分解 | 完整假设、证明、失效反例；精确小模型验证 |
| 4 Recoverable Inference | 分支状态、互斥前沿、恢复、计算分配、学习势 | 可执行方法、复杂度/资源记账、接口与不变量 |
| 5 Experiments | 机制干预、同输入同资源主表、公开方法复现表 | 两真实数据集、三种子、全对照、审计与失败事件 |
| 6 Limitations | 候选外质量、模型失配、窗口过期、未见/已见评价边界 | 不利样例、未恢复事件、无法认证的前沿比例 |
| Appendix | 完整证明、配置、额外基线、原生协议与错误审计 | 可追溯 manifests、指标单位和版本 |

拟主张的三个贡献分别对应：

1. 身份压缩失效机制：需要 M0–M4 干预、独立强后端和错误传播事件共同支持，当前尚未证实。
2. 可恢复联合假设表示：由完整 bank、合法性/完备性测试、迟到消歧恢复及不可恢复消融支持。
3. 风险相关计算分配：由相同势函数下的固定顺序、上界优先、学习优先和同资源 MHT
   成本曲线支持。仅训练一个优先级网络不构成实证贡献。

## 4. 论文表格设计

### Table 1：机制诊断

行包括既有车端、既有路端、M0、M1、M2-road-reference、M3-original-residual-score、M4-birth-only。
列为 car HOTA、AssA、IDF1、AMOTA、AMOTP、FP/FN、IDS，以及诊断事件统计。
三种子方法给均值与样本标准差，确定性对照单列数值。表下注明 M3 同时影响关联 cost、
birth 和 update，不是纯 birth-only；路端仍用车端时基与公共姿态参照。

### Table 2：固定输入与同资源机制主表

按 SPD 与 V2V4Real 分成两个 panel。行包括强单端、几何融合、learned+CI、JPDA/PKF、
MHT、同势固定 Top-K、不可恢复图、完整方法。列为 HOTA、AssA、IDF1、AMOTA、FP/FN、
峰值内存和尾延迟。明确每个方法的 detector/embedding 与资源上限，未达到可比条件
的方法不进入同一排名。原生不同 AMOTP 不合并成一列跨数据集平均值。

### Table 3：公开方法复现

SPD 的 CoopTrack、SparseCoop、Long-SCOPE 与 V2V4Real 的 DMSTrack 按数据、频率、
标签版本和 detector 分块。报告复现结果、原始 protocol、适配范围及偏差，避免把
文献数字与本机统一输入结果拼接。SparseCoop label-cleaned 2 Hz 单列。

### Table 4：恢复与计算消融

固定训练势与实际资源，逐项移除原始因子前沿、历史特征、恢复机制和学习优先级。
列为 HOTA、IDF1、真实恢复率、未决比例、峰值内存、尾延迟与展开数。普通 MHT 的
多个 K 作为资源对照，而不是只与最小 K 比较。窗口外不可恢复事件单列，不从分母删除。

## 5. 图示设计

| 图 | 版面与数据 | 要回答的问题 | 防止误导的要求 |
|---|---|---|---|
| Figure 1 | 三个时刻的真实交叉/遮挡序列；同轴展示分支质量与最终 ID | 后续证据是否支持此前被压缩的身份？ | 同一固定案例；原始观测和 GT 只在离线图层显示；失败方法不改历史输出 |
| Figure 2 | 左：显式叶子与未展开互斥前沿；中：新证据更新；右：当前动作和 audit | 恢复能力保存在哪里？ | 标出原始因子存储成本与恢复窗口；不画成任意被删除分支都可恢复 |
| Figure 3 | 横轴精确遗漏质量，纵轴数值上界；另画证据似然比与 \(\eta_y\) | 理论界是否正确、是否过松？ | 穷举真值独立计算；区分模型内量与真实校准误差 |
| Figure 4 | HOTA/IDF1 对总内存与尾延迟的 Pareto 曲线 | 是否只是使用更多计算？ | 同硬件、同输入、全部 MHT K；包含前沿和原始因子成本 |
| Figure 5 | 身份错误持续时间及恢复事件时间线 | 恢复是否缩短真实错误，而不是改好看的框？ | 展示未恢复/右删失样本，失败事件与成功事件同时展示 |

在合格真实数据结果存在前，这些仅是图示规格，不生成带虚构数字的曲线或示例图。

## 6. 一手文献与新颖性边界

文献核对日期：2026-09-12。以下链接指向出版方、作者页面或官方代码。
现有方法的训练数据、代码版本与协议兼容性仍须在复现前逐项核实。

- [CoopTrack，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_CoopTrack_Exploring_End-to-End_Learning_for_Efficient_Cooperative_Sequential_Perception_ICCV_2025_paper.html)：已有实例级通信与学习式跨端关联；这些不能作为本文独占贡献。
- [Long-SCOPE，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Long-SCOPE_Fully_Sparse_Long-Range_Cooperative_3D_Perception_CVPR_2026_paper.html)：已有长距离稀疏协同感知与上下文关联；需要比较具体表示和推断行为。
- [SparseCoop，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/37952)：已有运动学查询与 matched/unmatched 聚合；不能把保留未匹配观测本身写成创新。
- [Multiple Hypothesis Tracking Revisited，ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.html)：已有多假设历史与分支相关外观建模；必须比较资源匹配的 MHT。
- [RAPNet，IV 2024](https://arxiv.org/abs/2604.01696)：学习式 ranked assignment 已存在。该 arXiv 条目上传于 2026 年，但标注会议为 IV 2024，不能称为新的 2026 年会议工作。
- [DMSTrack，ICRA 2024](https://eddyhkchiu.github.io/dmstrack.github.io/)及[作者代码](https://github.com/eddyhkchiu/DMSTrack)：V2V4Real 上的可微多传感器滤波对照；官方展示的结果不直接替代本研究的固定输入复现。
- [V2V4Real 官方数据代码](https://github.com/ucla-mobility/V2V4Real)：本研究采用官方 test 划分、car-only 评价；`validation_dir` 可指向 test，不按字段名认定 split。下载版本、重复片段及公开权重来源须另核，见[执行协议](v2v4real-official-test-protocol.md)。

### 已核书目字段

以下 BibTeX 仅采用已核作者、标题、会议/期刊、年份和 URL；没有完整核定的 DOI 或
页码不填。RAPNet 用会议年份 2024，arXiv 仅作访问地址。正式文献库应在投稿前复核。

```bibtex
@inproceedings{Zhong_2025_CoopTrack,
  author = {Zhong, Jiaru and Wang, Jiahao and Xu, Jiahui and Li, Xiaofan and Nie, Zaiqing and Yu, Haibao},
  title = {CoopTrack: Exploring End-to-End Learning for Efficient Cooperative Sequential Perception},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year = {2025},
  url = {https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_CoopTrack_Exploring_End-to-End_Learning_for_Efficient_Cooperative_Sequential_Perception_ICCV_2025_paper.html}
}

@inproceedings{Wang_2026_LongSCOPE,
  author = {Wang, Jiahao and Xu, Zikun and Zhang, Yuner and Jiang, Zhongwei and Lu, Chenyang and Yang, Shuocheng and Wang, Yuxuan and Zhong, Jiaru and Zhang, Chuang and Xu, Shaobing and Wang, Jianqiang},
  title = {Long-SCOPE: Fully Sparse Long-Range Cooperative 3D Perception},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2026},
  url = {https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Long-SCOPE_Fully_Sparse_Long-Range_Cooperative_3D_Perception_CVPR_2026_paper.html}
}

@article{Wang_2026_SparseCoop,
  author = {Wang, Jiahao and Jiang, Zhongwei and Sun, Wenchao and Zhong, Jiaru and Yu, Haibao and Zhang, Yuner and Lu, Chenyang and Zhang, Chuang and He, Lei and Xu, Shaobing and Wang, Jianqiang},
  title = {SparseCoop: Cooperative Perception with Kinematic-Grounded Queries},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2026},
  doi = {10.1609/aaai.v40i12.37952},
  url = {https://ojs.aaai.org/index.php/AAAI/article/view/37952}
}

@inproceedings{Kim_2015_MHT,
  author = {Kim, Chanho and Li, Fuxin and Ciptadi, Arridhana and Rehg, James M.},
  title = {Multiple Hypothesis Tracking Revisited},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year = {2015},
  url = {https://openaccess.thecvf.com/content_iccv_2015/html/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.html}
}

@inproceedings{Dehler_2024_RAPNet,
  author = {Dehler, Robin and Herrmann, Martin and Strohbeck, Jan and Buchholz, Michael},
  title = {A Graph Neural Network Approach for Solving the Ranked Assignment Problem in Multi-Object Tracking},
  booktitle = {2024 IEEE Intelligent Vehicles Symposium (IV)},
  year = {2024},
  url = {https://arxiv.org/abs/2604.01696}
}

@inproceedings{Chiu_2024_DMSTrack,
  author = {Chiu, Hsu-kuang and Wang, Chien-Yi and Chen, Min-Hung and Smith, Stephen F.},
  title = {Probabilistic 3D Multi-Object Cooperative Tracking for Autonomous Driving via Differentiable Multi-Sensor Kalman Filter},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year = {2024},
  url = {https://eddyhkchiu.github.io/dmstrack.github.io/}
}

@inproceedings{Xu_2023_V2V4Real,
  author = {Xu, Runsheng and Xia, Xin and Li, Jinlong and Li, Hanzhao and Zhang, Shuo and Tu, Zhengzhong and Meng, Zonglin and Xiang, Hao and Dong, Xiaoyu and Song, Rui and Yu, Hongkai and Zhou, Bolei and Ma, Jiaqi},
  title = {V2V4Real: A Real-world Large-scale Dataset for Vehicle-to-Vehicle Cooperative Perception},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2023},
  url = {https://github.com/ucla-mobility/V2V4Real}
}
```

未列出的 JPDA/PKF 具体实现必须在 baseline 冻结时补充准确文献和版本，不能仅以方法
家族名称冒充完成复现。参考文献中不得保留检索工具的内部 `turn...` 标记。
