# B0服务配置修复

两项B0的attempt0都在加载模型时失败，0场执行：模板variant=check要求ck_query/ck_out，但B0原权重没有这两个检查头。

只在closure launcher对B0生成variant=base运行副本，记录原冻结描述、attempt输入和运行副本SHA。冻结描述、模型及核心评测代码不改；其余34项不变。

两份0场输出/日志移动到各自attempt0/failed_output，旧FAILED终态保存为attempt0/TERMINAL_FAILED_CHECK.json。APPLIED.json保留所有原路径→归档路径、字节数和SHA。原attempt0的STARTED/EXIT不改，没有抹除失败。

只授权attempt1一次技术重试；再次失败保留FAILED，不自动加attempt2。只有A100-2的闭环CPU守护重载，GPU进程集合未变，没有向GPU进程发信号。STATUS_AFTER.json记录实际候卡/运行状态；CPU通过不等于160场已跑完。
