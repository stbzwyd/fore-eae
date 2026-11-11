# 已完成的选择性响应诊断（core步骤边界代理）

| 模型 | 空指令 边界/中段均值 | 换手 | 换物体 | motion |
|---|---:|---:|---:|---:|
|P9000|1.825|47.430|2.616|0.668|
|bn9000|2.199|64.128|3.233|0.523|
|ctrl42|1.121|1.417|2.098|0.940|
|expanded_bn|2.775|21.072|3.638|0.682|
|expanded_plain|3.609|22.692|2.981|0.837|

5模型都已完成320帧代理面板。held8缺RGB，未开展该面板。分层是步骤边界，不等于真实反事实轨迹分岔。

- Ratio not uniformly greater in bottleneck than plain; expanded empty, arm and motion ratios are lower, object is higher.
- All four CF models have motion boundary/mid mean-L2 ratio below1. This proxy does not support a general only-at-divergence language-response mechanism.
- Small-data arm mean ratios47.43/64.13 coexist with boundary median lower than mid median. Do not interpret mean ratio as response at most boundary frames.
- Offline response magnitude is not direction correctness, rollout success, or a new behavior result.
