# 验证边界

| 编号 | 问题 | 现有证据的边界 | 缺少的对照 |
| ---: | --- | --- | --- |
| 1 | [全空间误差](../test-reports/02-elastic/fullspace.md) | 同批对照确认旧参考解的时间处理引入误差 | 剩余误差尚未分解为源表示、空间离散与边界影响 |
| 2 | [全空间网格加密](../../results/elastic/README.md) | 固定 26 个测点、时间步和吸收层厚度后，三档网格误差逐级下降 | 原五网格末级微升的原因未分离，中心垂直点力对照不能确定偏心三方向点力的收敛阶 |
| 3 | [浅源与自由表面](../test-reports/05-large-domain/halfspace.md) | 地表源与 1 m 源的连续性仅说明相近埋深的响应接近 | 严格地表源的谱阶对照及 1 km 基线尚待细化参考解复核 |
| 4 | [历史埋深扫描](../test-reports/05-large-domain/layered.md) | PyFK 的地表源采用 1 m 近似，22×22×11 分层模型已补测恰好位于 500 m 界面上的点源（与 PyFK `499.9/500.1 m` 误差 `0.15%`） | 50×50×25 大型分层模型 1 km 精确界面点源尚未单独测 |
| 5 | [有限 Q](../test-reports/03-viscoelastic/attenuation.md) | 横波已有传播验收门限，纵波仅作探索性对照 | 已补充[全波形对照](../../results/sls/README.md)，修正记忆变量更新顺序并扩大计算域后横向误差最高 0.89%，纵波未设门限 |
| 6 | [后端一致性](../test-reports/06-consistency/backend.md) | 18³ `fullspace-cubic`（FP32/FP64）与 `finite-q-propagation`（SLS）的 CPU-MPI vs CUDA 及单卡 `*_mpi_cuda` 自动降维已验证通过 | 多卡 `MPI+CUDA` 跨卡 halo 交换需 ≥2 GPU 环境复测 |
| 7 | [断点续算](../test-reports/07-engineering/restart.md) | 已修复 FP32 `time_s` 与全局 DOF `pml_damping`，并由 `tests/test_restart_trajectory.py` 验证 C-PML+SLS 下 CPU-MPI 逐位一致、CUDA FP32 `~2e-7`/FP64 `~1e-15` | 仅覆盖小网格验证 |
| 8 | [专项正演配置](../../examples/forward-benchmarks/README.md) | LOH 点力变体不能直接对照原始矩张量基准；PyFK 全部算例（含 `loh1`/`loh3`/`layered-50x50x25`/`layer-surface-source-cpp` 及 SLS 三机制）`dk=0.003125` vs `0.00625` 差异均 ≤ `7.95e-6` | 尚未验证原始矩张量 LOH.1/LOH.3 基准 |
| 9 | [周期平面波空间收敛](../../results/refinement/README.md) | 仅验证均匀弹性介质中沿 x 轴传播的单频波，[单精度复测](../../results/precision/README.md)中，P 波从 16³ 加密至 24³ 后，时间外推位移误差回升，观测阶为 −0.28 | 精细网格需用双精度复核，尚不能据此确定斜入射、多频波或点源的空间收敛阶 |
| 10 | [大型分层模型](../../results/elastic/README.md) | 已完成分层小域与扩大域对照，水平加密降低了部分晚窗残差；`late0..4` PyFK `dk=0.003125` 复核全窗差异 ≤ `1.14e-6`、晚窗 ≤ `4.28e-5` | 加密记录止于 7.3 秒，尚缺其后至 10 秒的对照 |
| 11 | [非均匀网格的吸收层宽度](../../preprocess/cli.py#L321) | Python 和 C++ 对规则编号的直角网格按各面实际单元跨度计算，已核对非均匀底层 | 每个面使用一个宽度，尚未验证沿面变化的吸收层 |
| 12 | [弹性界面反射与透射](../../results/elastic/README.md) | 等波速、密度跳变的正入射 P、S 波已与理论系数对照 | 尚未验证波速跳变、斜入射和波型转换 |
