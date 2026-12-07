# V2V 全部 81 个单元最终验收结果

2026-11-27，单元 0–80 全部按修订 CI 统一口径通过六项独立验收并完成来源汇合。总覆盖 **81/81**，待验收、待来源汇合和待写入索引的单元均为 **0**。覆盖 **17,937 个事件、2,084,455 条因子行**，按单元累计。[总覆盖索引](revised-coverage-index.json) · [统一验收口径](project-acceptance-reference.json)

核对范围包括三组种子（1337、2027、3407）、九条序列、三档延迟（0、100、200 ms）的全部组合。本次逐项核对了索引的凭证 SHA-256、统一参考摘要、数据库摘要、事件数、因子行数，以及原始特征、因子、结构、因果、条件动作搜索、独立状态重算六类来源。各单元计数与登记执行计划相符。

## 后续待办

- **单元验收已收口。** 81 个单元均有来源汇合凭证，无需补跑或补录。
- **队列与指标已验收。** 九组 17,937 帧次、7,687,730 个预测框均通过独立转换验收，九组正式指标已独立核对并汇入论文主表。RTX 5090 三组复跑按正式跨平台口径通过 3/3。[正式指标与复跑回执](nine-cohort-formal-metrics.md)
- **论文比较与披露。** 主方法、M1、learned+CI、M2、M3 已汇入同协议正式对照表。前四种方法的辅助指标已汇表，M3 辅助指标等待空闲四卡。[论文主表](native-methods-comparison.md) · [辅助对照表](native-methods-trackeval-comparison.md) · [剩余实验](remaining-experiments.md) · [数据重叠与发布边界](../../v2v4real-overlap-and-release.md)

## 逐单元结果

序列列省略公共前缀 `testoutput_CAV_data_`。点击“通过”可打开该单元的汇合凭证。

| 单元 | 种子 | 序列 | 延迟（ms） | 事件 | 因子行 | 六项验收与来源汇合 |
| ---: | ---: | --- | ---: | ---: | ---: | --- |
| 0 | 1337 | 2022-03-15-09-54-40_0 | 0 | 147 | 12,189 | [通过](revised-direct-historical-joins/unit0-revised-source-join.json) |
| 1 | 1337 | 2022-03-15-10-29-43_3 | 0 | 114 | 9,508 | [通过](revised-direct-historical-joins/unit1-revised-source-join.json) |
| 2 | 1337 | 2022-03-15-10-29-43_4 | 0 | 144 | 11,194 | [通过](revised-direct-historical-joins/unit2-revised-source-join.json) |
| 3 | 1337 | 2022-03-17-10-50-46_0 | 0 | 198 | 25,344 | [通过](revised-direct-historical-joins/unit3-revised-source-join.json) |
| 4 | 1337 | 2022-03-17-10-50-46_1 | 0 | 180 | 23,040 | [通过](revised-direct-historical-joins/unit4-revised-source-join.json) |
| 5 | 1337 | 2022-03-17-11-02-23_1 | 0 | 310 | 39,484 | [通过](revised-receipt-readbacks/unit5-resumed-joined-839342b4feee399c053243cc3eb480b05371d6c59162c6360b9615ff9e8baa5d.json) |
| 6 | 1337 | 2022-03-17-11-02-23_2 | 0 | 304 | 38,754 | [通过](revised-direct-historical-joins/unit6-revised-source-join.json) |
| 7 | 1337 | 2022-03-17-11-51-42_0 | 0 | 221 | 28,288 | [通过](revised-direct-historical-joins/unit7-revised-source-join.json) |
| 8 | 1337 | 2022-03-21-09-35-07_7 | 0 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit8/unit8-source-join.json) |
| 9 | 1337 | 2022-03-15-09-54-40_0 | 100 | 147 | 12,189 | [通过](revised-direct-historical-joins/unit9-revised-source-join.json) |
| 10 | 1337 | 2022-03-15-10-29-43_3 | 100 | 114 | 9,508 | [通过](revised-direct-historical-joins/unit10-revised-source-join.json) |
| 11 | 1337 | 2022-03-15-10-29-43_4 | 100 | 144 | 11,194 | [通过](revised-direct-historical-joins/unit11-revised-source-join.json) |
| 12 | 1337 | 2022-03-17-10-50-46_0 | 100 | 198 | 25,344 | [通过](revised-direct-historical-joins/unit12-revised-source-join.json) |
| 13 | 1337 | 2022-03-17-10-50-46_1 | 100 | 180 | 23,040 | [通过](revised-direct-historical-joins/unit13-revised-source-join.json) |
| 14 | 1337 | 2022-03-17-11-02-23_1 | 100 | 310 | 39,484 | [通过](revised-receipt-readbacks/unit14-resumed-joined-9bc5cd3e41aa8b632e4577388592add597395f9605d63bfeed5bb2368d52e37d.json) |
| 15 | 1337 | 2022-03-17-11-02-23_2 | 100 | 304 | 38,754 | [通过](revised-direct-historical-joins/unit15-revised-source-join.json) |
| 16 | 1337 | 2022-03-17-11-51-42_0 | 100 | 221 | 28,288 | [通过](revised-direct-historical-joins/unit16-revised-source-join.json) |
| 17 | 1337 | 2022-03-21-09-35-07_7 | 100 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit17/unit17-strict-six-check-join.json) |
| 18 | 1337 | 2022-03-15-09-54-40_0 | 200 | 147 | 12,157 | [通过](revised-receipt-readbacks/unit18-joined-3754ede6596770305e7967144d0e4774211e94d5ac562294e59c44dd1e266af0.json) |
| 19 | 1337 | 2022-03-15-10-29-43_3 | 200 | 114 | 9,444 | [通过](revised-receipt-readbacks/unit19-joined-83e9fe70f500fd269b330788b4f2bf7b1b3b5b22fb1adf2ce2cf8122104b8fc4.json) |
| 20 | 1337 | 2022-03-15-10-29-43_4 | 200 | 144 | 11,159 | [通过](revised-receipt-readbacks/unit20-joined-74c6cfb20cd4e61c300fff5c5f2657c1b60e6b69f571c6259fafd49fb8f6aaa9.json) |
| 21 | 1337 | 2022-03-17-10-50-46_0 | 200 | 198 | 25,280 | [通过](revised-receipt-readbacks/unit21-joined-a85341565720ead62fb97ac564a26ab98651ed6720f231ab5fc4a57376269b24.json) |
| 22 | 1337 | 2022-03-17-10-50-46_1 | 200 | 180 | 22,976 | [通过](revised-receipt-readbacks/unit22-joined-75c3cdbf6f0e22c9d0b6b2225d7f0324a32f2d93da04ea6586927aafd1ee78ee.json) |
| 23 | 1337 | 2022-03-17-11-02-23_1 | 200 | 310 | 39,420 | [通过](revised-receipt-readbacks/unit23-resumed-joined-7584fd3724d3d7e290047f356477a3faf4996669b9289af27fff9abfe11baf46.json) |
| 24 | 1337 | 2022-03-17-11-02-23_2 | 200 | 304 | 38,690 | [通过](ssh216-join-readbacks/unit24/unit24-strict-six-check-join.json) |
| 25 | 1337 | 2022-03-17-11-51-42_0 | 200 | 221 | 28,224 | [通过](revised-receipt-readbacks/unit25-joined-ab9a7c6c00f4881e5899a9f1fa1a4d269d322ae3afd73ba99542677d45fdaea5.json) |
| 26 | 1337 | 2022-03-21-09-35-07_7 | 200 | 375 | 47,936 | [通过](ssh216-join-readbacks/unit26/unit26-revised-six-check-join.json) |
| 27 | 2027 | 2022-03-15-09-54-40_0 | 0 | 147 | 10,202 | [通过](revised-receipt-readbacks/unit27-joined-6f04616061074ccffff8a20f3956b64aa339d0b271448be1ae5bee7f43a8bca9.json) |
| 28 | 2027 | 2022-03-15-10-29-43_3 | 0 | 114 | 7,901 | [通过](revised-receipt-readbacks/unit28-joined-b95d301ddee0768d46cc4f8fe4f160faf54443508369f330c6d11e89ec79bd7b.json) |
| 29 | 2027 | 2022-03-15-10-29-43_4 | 0 | 144 | 8,589 | [通过](revised-receipt-readbacks/unit29-joined-c60ad0e430b4d4bcac3c02e703375978f71076a31e16c2d466a5ef5ef7d3d797.json) |
| 30 | 2027 | 2022-03-17-10-50-46_0 | 0 | 198 | 25,276 | [通过](revised-receipt-readbacks/unit30-joined-d0c77faf5359272589696afff470438ae69b7a14ed8cf57a56c132b92454c891.json) |
| 31 | 2027 | 2022-03-17-10-50-46_1 | 0 | 180 | 23,040 | [通过](revised-receipt-readbacks/unit31-joined-8f2683f7516f1c2f5bd34b6f8e4bd2e95a72fb36e75130e918f08fa3ed5ff4c7.json) |
| 32 | 2027 | 2022-03-17-11-02-23_1 | 0 | 310 | 39,651 | [通过](revised-receipt-readbacks/unit32-resumed-joined-f53091216fb5a6411917bbfb2e12258492b986ce0f1db3309748002c06c56622.json) |
| 33 | 2027 | 2022-03-17-11-02-23_2 | 0 | 304 | 38,739 | [通过](ssh216-join-readbacks/unit33/unit33-strict-six-check-join.json) |
| 34 | 2027 | 2022-03-17-11-51-42_0 | 0 | 221 | 28,288 | [通过](revised-receipt-readbacks/unit34-joined-d2a9cf5862ea5cbb8848cbf77721e1ae03b30d5b454b3138db18e399188168c2.json) |
| 35 | 2027 | 2022-03-21-09-35-07_7 | 0 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit35/unit35-revised-six-check-join.json) |
| 36 | 2027 | 2022-03-15-09-54-40_0 | 100 | 147 | 10,202 | [通过](revised-receipt-readbacks/unit36-joined-6f23783c051c396a8501d6a6f2d73f4c3899e3e818500dd1aac905de8685f194.json) |
| 37 | 2027 | 2022-03-15-10-29-43_3 | 100 | 114 | 7,901 | [通过](revised-receipt-readbacks/unit37-joined-efead4ec07bcc3b5c2b43dfd38b251be56cb8c60e47aebc3d6d440604d54a12b.json) |
| 38 | 2027 | 2022-03-15-10-29-43_4 | 100 | 144 | 8,589 | [通过](revised-receipt-readbacks/unit38-joined-246bb55f1cc0820fef9dc7a45a06b9759c0a7c5499cc4f1728205e8b51c53ee9.json) |
| 39 | 2027 | 2022-03-17-10-50-46_0 | 100 | 198 | 25,276 | [通过](revised-receipt-readbacks/unit39-joined-87dfcfacd2e398ecd1ef8053ba0689069f958fbce67378dcea33e0abf4e5e277.json) |
| 40 | 2027 | 2022-03-17-10-50-46_1 | 100 | 180 | 23,040 | [通过](revised-receipt-readbacks/unit40-joined-75c7f16a9adbf3b422331d7a27047046bce5408d4e8d691a98cf36285e9f5094.json) |
| 41 | 2027 | 2022-03-17-11-02-23_1 | 100 | 310 | 39,651 | [通过](revised-receipt-readbacks/unit41-resumed-joined-16205ff98c4cd713263e792ed7958a29c15c718ea5bd2e783ae415be3dc1798c.json) |
| 42 | 2027 | 2022-03-17-11-02-23_2 | 100 | 304 | 38,739 | [通过](revised-receipt-readbacks/unit42-joined-f3f49c4288f321ebae54f7b070c71365ebfd56985e03f594ac77af5aeb1fc1d6.json) |
| 43 | 2027 | 2022-03-17-11-51-42_0 | 100 | 221 | 28,288 | [通过](revised-receipt-readbacks/unit43-joined-0a33d925518384485bdf76850022df647c53b4f8a4bdf5d9c9510a091a6acca1.json) |
| 44 | 2027 | 2022-03-21-09-35-07_7 | 100 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit44/unit44-strict-six-check-join.json) |
| 45 | 2027 | 2022-03-15-09-54-40_0 | 200 | 147 | 10,172 | [通过](revised-receipt-readbacks/unit45-joined-0d685792133f896d1c4c2be9e3fbec6f52753df9e7c1688e75f75115f73b4fa5.json) |
| 46 | 2027 | 2022-03-15-10-29-43_3 | 200 | 114 | 7,859 | [通过](revised-receipt-readbacks/unit46-joined-2e698f881cc3741b7a1c2fb8375949c99e7efd8a51357240109d2e7321446f5c.json) |
| 47 | 2027 | 2022-03-15-10-29-43_4 | 200 | 144 | 8,565 | [通过](revised-receipt-readbacks/unit47-joined-d6f93cdfc3265e179f20b5a480a0430550afaa15fa4b37939ff806feaedff2b4.json) |
| 48 | 2027 | 2022-03-17-10-50-46_0 | 200 | 198 | 25,212 | [通过](revised-receipt-readbacks/unit48-joined-ee2c35655e34ddc18c606aca44ccc5d2b38f1ac1147984df1d290fdfdd168ad0.json) |
| 49 | 2027 | 2022-03-17-10-50-46_1 | 200 | 180 | 22,976 | [通过](revised-receipt-readbacks/unit49-joined-f88ac3791831144dade9cc277c48c496b42630aba812bd1faaeac713658150e7.json) |
| 50 | 2027 | 2022-03-17-11-02-23_1 | 200 | 310 | 39,587 | [通过](revised-receipt-readbacks/unit50-resumed-joined-43617188d42418b8d0a9daf4a41ee948f11c431ef160cfe63488b633b50674ad.json) |
| 51 | 2027 | 2022-03-17-11-02-23_2 | 200 | 304 | 38,675 | [通过](ssh216-join-readbacks/unit51/unit51-strict-six-check-join.json) |
| 52 | 2027 | 2022-03-17-11-51-42_0 | 200 | 221 | 28,224 | [通过](revised-receipt-readbacks/unit52-joined-c5bfc3f162ac53ccf9e8dff3a0449500601c54931c5de12daf1d4f7fd3053eef.json) |
| 53 | 2027 | 2022-03-21-09-35-07_7 | 200 | 375 | 47,936 | [通过](revised-receipt-readbacks/unit53-roundoff-join-88659198ad72e286cc71c899de82313a8337ecbad8de83b4dc40c67ddf0b95ce.json) |
| 54 | 3407 | 2022-03-15-09-54-40_0 | 0 | 147 | 10,645 | [通过](revised-receipt-readbacks/unit54-joined-d18b8dd398696fc10a85f7bacfa078630bffdc0bb8fa26e7e32f5d701aa8e3c4.json) |
| 55 | 3407 | 2022-03-15-10-29-43_3 | 0 | 114 | 7,150 | [通过](revised-receipt-readbacks/unit55-joined-7528ae5fe2feb1acf5521c3672a3bdf5e8139e72443b895220b1f434f5c44278.json) |
| 56 | 3407 | 2022-03-15-10-29-43_4 | 0 | 144 | 9,207 | [通过](revised-receipt-readbacks/unit56-joined-3286ed196575f80b21ad20f56a1942b84cbae2a3f947be87fbea7c03c0b4aab3.json) |
| 57 | 3407 | 2022-03-17-10-50-46_0 | 0 | 198 | 25,166 | [通过](revised-receipt-readbacks/unit57-joined-a111533ced3acc1a454e09518f6449e450dc4248eea2c5956673bf60e56daf25.json) |
| 58 | 3407 | 2022-03-17-10-50-46_1 | 0 | 180 | 23,040 | [通过](revised-receipt-readbacks/unit58-joined-125d049906b6bb502d4480bc259cf7b8d46e27292fab847afe1f2d2490fa0984.json) |
| 59 | 3407 | 2022-03-17-11-02-23_1 | 0 | 310 | 39,455 | [通过](revised-receipt-readbacks/unit59-resumed-joined-316ef9fac6b82d9dff606ed8f72925b6b3d2eda2b9b647fd4ea938720809dce2.json) |
| 60 | 3407 | 2022-03-17-11-02-23_2 | 0 | 304 | 38,881 | [通过](revised-receipt-readbacks/unit60-joined-8d9722a3fd572d8bfd68a5b083ce4020c1ef139bba77f6a912de08a814db1a06.json) |
| 61 | 3407 | 2022-03-17-11-51-42_0 | 0 | 221 | 28,288 | [通过](revised-receipt-readbacks/unit61-joined-ab04dcd8ebd13699b670529b4fd9d4682a6891f3f887c07f04caa6dea9e4f5fb.json) |
| 62 | 3407 | 2022-03-21-09-35-07_7 | 0 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit62/unit62-revised-six-check-join.json) |
| 63 | 3407 | 2022-03-15-09-54-40_0 | 100 | 147 | 10,645 | [通过](revised-receipt-readbacks/unit63-joined-9b6df2d25066b9f2d7ad4376b5da060a8c348e98b3acd3fc61a8ac82dd014cd1.json) |
| 64 | 3407 | 2022-03-15-10-29-43_3 | 100 | 114 | 7,150 | [通过](revised-receipt-readbacks/unit64-joined-06b995f72b0cb320c4ab737a6a141adf986a4541fa6cf2c6f7d742392737aa25.json) |
| 65 | 3407 | 2022-03-15-10-29-43_4 | 100 | 144 | 9,207 | [通过](revised-receipt-readbacks/unit65-joined-3c624bae11d63c73b5b33625e9a54c7d3e54f3b79c26a9969ee2ef5307064c12.json) |
| 66 | 3407 | 2022-03-17-10-50-46_0 | 100 | 198 | 25,166 | [通过](revised-receipt-readbacks/unit66-joined-527542cb46a53ce2467aeb58d452f0201565280db8bedcf9fbdfba5a4b1aba98.json) |
| 67 | 3407 | 2022-03-17-10-50-46_1 | 100 | 180 | 23,040 | [通过](revised-receipt-readbacks/unit67-joined-4647c602f74f1a64cfb8ff7473a422216864075cc72fd0f38b6323ad0b9cccb1.json) |
| 68 | 3407 | 2022-03-17-11-02-23_1 | 100 | 310 | 39,455 | [通过](ssh216-join-readbacks/unit68/unit68-revised-six-check-join.json) |
| 69 | 3407 | 2022-03-17-11-02-23_2 | 100 | 304 | 38,881 | [通过](revised-receipt-readbacks/unit69-joined-6e1a1a01921176d3e1c6c6a29c1c08a4067a4f960210bd4c4f66d6c4b81341d4.json) |
| 70 | 3407 | 2022-03-17-11-51-42_0 | 100 | 221 | 28,288 | [通过](revised-receipt-readbacks/unit70-joined-a7a6d8e3dca7e8ec4c4e7b90040ca53dc5a00f3496c3f1fe733585195f1ebb83.json) |
| 71 | 3407 | 2022-03-21-09-35-07_7 | 100 | 375 | 48,000 | [通过](ssh216-join-readbacks/unit71/unit71-strict-six-check-join.json) |
| 72 | 3407 | 2022-03-15-09-54-40_0 | 200 | 147 | 10,612 | [通过](revised-receipt-readbacks/unit72-joined-fc162d2ea7f9b7f2ad9ec135ab9a6ec03aa8fe5de4a3aea69aac2e65d8d92342.json) |
| 73 | 3407 | 2022-03-15-10-29-43_3 | 200 | 114 | 7,089 | [通过](revised-receipt-readbacks/unit73-joined-9a457246737ec59555b4aa51f47284540dd4efc5360b14961a04a8df4bd66db1.json) |
| 74 | 3407 | 2022-03-15-10-29-43_4 | 200 | 144 | 9,178 | [通过](revised-receipt-readbacks/unit74-joined-aefe81229da327a6e440bbe7a8ab40c23a1421643b88fc29fd166beaf7bb0830.json) |
| 75 | 3407 | 2022-03-17-10-50-46_0 | 200 | 198 | 25,102 | [通过](ssh216-join-readbacks/unit75/unit75-strict-six-check-join.json) |
| 76 | 3407 | 2022-03-17-10-50-46_1 | 200 | 180 | 22,976 | [通过](revised-receipt-readbacks/unit76-joined-b0038dcddbde1fc8268376845ffa26c9312b1c2c40232bfe8caf1d207f001efe.json) |
| 77 | 3407 | 2022-03-17-11-02-23_1 | 200 | 310 | 39,391 | [通过](ssh216-join-readbacks/unit77/unit77-revised-six-check-join.json) |
| 78 | 3407 | 2022-03-17-11-02-23_2 | 200 | 304 | 38,817 | [通过](ssh216-join-readbacks/unit78/unit78-strict-six-check-join.json) |
| 79 | 3407 | 2022-03-17-11-51-42_0 | 200 | 221 | 28,224 | [通过](revised-receipt-readbacks/unit79-joined-604e5d03b43e4b54df99ae2b90b7949979d0f499a580c8ff4a38ce09aaaf05c3.json) |
| 80 | 3407 | 2022-03-21-09-35-07_7 | 200 | 375 | 47,936 | [通过](ssh216-join-readbacks/unit80/unit80-revised-six-check-join.json) |
| **合计** | | | | **17,937** | **2,084,455** | **81/81** |
