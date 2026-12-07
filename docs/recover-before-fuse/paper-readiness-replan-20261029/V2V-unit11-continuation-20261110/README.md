# V2V单元11接续

单元11于16:55完成生产，16:59正常接续独立验收，17:18完成六项检查，17:19完成55份注册产物读回。已汇入[总覆盖索引](../V2V-eleven-qualified-units-coverage-20261110.json)。

单元11范围为seed1337、序列 `testoutput_CAV_data_2022-03-15-10-29-43_4`、100 ms延迟、144个事件和11,194行因子。

来源预检于北京时间14:43:38通过。生产任务于14:43:58由 `ubuntu26-2:gpu0,1,2,3` 接取，14:45仍在运行。ClearML任务名沿用了114事件的旧标签，实际单元范围以封存源码、预检记录和112接续器中的144事件为准。[生产任务](http://10.100.35.118:8080/projects/8b764cc64f514cf3bafabc4db763c038/experiments/193a2ee28e544734933197261b4bdd98/output/log)

112接续根目录为 `/home/lbin/rbf-V2V-unit11-static-candidate-preparation-20261110`。接续器PID为1553302，状态文件为 `unit11-chain-controller-current.json`。生产成功且四卡重新准入后，由该接续器提交独立验收。

正式覆盖为[10/81](../V2V-ten-qualified-units-coverage-20261110.json)。单元12–14候选包已通过静态来源校验。14:45后四卡仍运行Teacher1337任务。
