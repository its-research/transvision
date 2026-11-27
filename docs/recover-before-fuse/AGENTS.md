# V2V 的 ClearML 调度

以后派发 V2V 单元计算时，每个 worker 至少同时运行两个不同的单元。只有一个单元就绪时，等到有可并行的单元再派发。进程数与单元数分开计算，核实每个单元实际启动的进程和 step 日志。单元计算通过修订验收目录的 prepare_control_census.ClearML 客户端派发。若工作程序沿用父任务常量，应显式登记 PARALLEL_UNITS 并在程序入口核对实际执行分组。
