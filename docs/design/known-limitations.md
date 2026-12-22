# 验证边界

| 编号 | 问题 | 现有证据的边界 | 缺少的对照 |
| ---: | --- | --- | --- |
| 1 | [全空间误差](../test-reports/02-elastic/fullspace.md) | 同批对照确认旧参考解的时间处理引入误差 | 剩余误差尚未分解为源表示、空间离散与边界影响 |
| 2 | [网格与扩域](../../results/forward-baseline/README.md) | 单卡五网格最后一级误差略增，实际采样点随网格变化 | 固定物理采样位置，分离时间步和吸收层厚度的影响 |
| 3 | [浅源与自由表面](../test-reports/05-large-domain/halfspace.md) | 地表源与 1 m 源的连续性仅说明相近埋深的响应接近 | 严格地表源的谱阶对照及 1 km 基线尚待细化参考解复核 |
| 4 | [历史埋深扫描](../test-reports/05-large-domain/layered.md) | PyFK 的地表源采用 1 m 近似，层界面两侧都有测试 | 尚未测试恰在层界面上的点源 |
| 5 | [有限 Q](../test-reports/03-viscoelastic/attenuation.md) | 横波已有传播验收门限，纵波仅作探索性对照 | 已补充[全波形对照](../../results/sls/README.md)，修正记忆变量更新顺序并扩大计算域后横向误差最高 0.89%，纵波未设门限 |
| 6 | [后端一致性](../test-reports/06-consistency/backend.md) | 当前 18³ 配置尚未复测 | 对齐 CPU 和 CUDA 在 4 s、7 s 附近的 x 向力应变快照 |
| 7 | [断点续算](../test-reports/07-engineering/restart.md) | 已核验状态读写与恢复入口 | 同一模型连续与恢复运行的逐步波场差分尚无记录 |
| 8 | [专项正演配置](../../examples/forward-benchmarks/README.md) | LOH 点力变体不能直接对照原始矩张量基准，PyFK 的等效 Q 与 SLS 存在差异 | [同本构对照](../../results/sls/README.md)后 LOH.3 最大速度相对 L2 为 0.339%，尚未逐点复核积分收敛 |
| 9 | [周期平面波空间收敛](../../results/refinement/README.md) | 仅验证均匀弹性介质中沿 x 轴传播的单频波，末帧观测阶随网格变化 | 尚不能据此确定斜入射、多频波或点源的空间收敛阶 |
| 10 | [大型分层模型](../../results/boundary/README.md) | 水平间距从 1000 米减至 500 米，14 千米处的相对 L2 从 7.067% 降至 0.457% | 点力离散与传播误差未单独分离，扩域对照只覆盖均匀模型 |
| 11 | [非均匀网格的吸收层宽度](../../preprocess/cli.py#L321) | Python 和 C++ 对规则编号的直角网格按各面实际单元跨度计算，已核对非均匀底层 | 每个面使用一个宽度，尚未验证沿面变化的吸收层 |
