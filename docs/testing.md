# 测试与验证方案

从改动范围选择检查，先验证局部逻辑，再运行受影响的完整算例。结果与适用范围见[测试结论索引](test-reports/README.md)。

## 测试分层

[算例总览](../examples/README.md)列出各组对照时需要固定的条件。
[专项算例](../examples/forward-benchmarks/README.md)中的五项点力正演可单独执行，周期平面波仅支持配置检查。

| 层级 | 内容 | 运行时机 | 判定方式 |
| --- | --- | --- | --- |
| L0 | Python/C++ 单元测试 | 每次修改 | 断言全部通过 |
| L1 | 小规模组件集成 | 每次构建或 CI | HDF5 往返、单元正演、MPI halo、CUDA 单元残差 |
| L2 | 三个主算例 | 定期或发布前 | 解析解/半解析解门限与后端一致性 |
| L3 | 浅源、地表源、扩域、网格研究 | 相关改动或专项研究 | 固定参数对照，不作为日常回归 |

## 正演基准与周期平面波实施计划

已保存[非周期单卡正演基准](../results/forward-baseline/README.md)。第一阶段仍需复核分层误差、网格收敛和跨后端一致性。第二、三阶段尚未执行。

### 第一阶段：建立改动前基准

1. 按[算例总览](../examples/README.md)执行非周期算例。全空间及五网格组检查波形误差与网格收敛，半空间和分层组检查自由表面与界面响应，有限 Q 组检查衰减与相位，掠入射和扩域组检查边界反射。选取相同输入对照 CPU 单进程、MPI 多进程和 CUDA。
1. 每组保存代码版本及未提交差异、配置、构建选项、后端、进程数和实际时间步长。保留固定坐标的原始波形、采样时刻、比较时间窗、参考解版本、误差指标及容差，在[测试结论索引](test-reports/README.md)登记结果与数据位置。
1. 分开记录理论精度和重复运行差异。缺少独立参考解时，基准仅用于检测行为变化。列明失败与缺测项，确认基准可复现并单独归档后再开始周期功能开发，后续复测另存。

### 第二阶段：增加周期平面波支持

1. 先实现单进程 CPU 弹性算例。保留单元几何坐标，将三对相对面上对应的 GLL 节点映射到同一全局自由度，统一处理棱和角。检查自由度总数、质量守恒及周期面连续性。
1. 周期模式关闭点力和 C-PML，按解析解初始化位移与速度，由离散运动方程计算初始加速度。允许指定求解步长，检查 CFL 稳定上限和输出间隔。保留非周期算例的默认行为。
1. 单进程验证通过后，按合并后的节点编号生成 MPI 交换表，核对跨进程质量与内力装配，再接入 CUDA 初始场并对照 CPU 波场。

### 第三阶段：验证收敛并复测原算例

1. 按[周期平面波设计](../examples/forward-benchmarks/README.md#%E5%A6%82%E4%BD%95%E6%AF%94%E8%BE%83)分别验证 P 波和 S 波。固定时间步长细化网格，再固定网格减小时间步长。在相同物理时刻计算全场误差和观测收敛阶，周期等价节点只计一次。
1. 使用第一阶段的输入和比较方法复测非周期算例。逐项报告相对原基准的变化及是否超出容差，查明超限原因后再决定是否更新基准。

## 自动化测试清单

### Python

| 文件 | 覆盖内容 |
| --- | --- |
| `tests/greenfun/test_cli.py` | 查询 CLI、输出格式、错误参数 |
| `tests/greenfun/test_index_cache.py` | tile 扫描、缓存命中/失效/损坏恢复 |
| `tests/greenfun/test_interpolator.py` | 三线性插值、边界、形状校验 |
| `tests/greenfun/test_library.py` | 单点/批量查询、源选择、异常输入 |
| `tests/greenfun/test_source_run.py` | tile 加载、懒加载、重叠节点去重 |
| `tests/preprocess/test_boundary_detector.py` | 外边界、自由表面/全空间 zmin、共享面 |
| `tests/preprocess/test_cfl_validator.py` | 弹性 CFL、C-PML 面/棱/角稳定上限、输出步长、stride 与非法参数 |
| `tests/preprocess/test_cli_integration.py` | Python 配置对 C++ 加速器保持权威 |
| `tests/preprocess/test_config_loader.py` | 配置加载与字段校验 |
| `tests/preprocess/test_config_writer.py` | `config.h5` 分组、类型与目录创建 |
| `tests/preprocess/test_cpp_preprocess_smoke.py` | C++ 预处理生成求解器可读分区；默认跳过 |
| `tests/preprocess/test_gll_geometry.py` | GLL 点/权重、Jacobian、质量与多单元几何 |
| `tests/preprocess/test_model_loader.py` | 材料默认值、callable 与类型 |
| `tests/preprocess/test_model_writer.py` | `model.h5`、PML 标记、SLS 元数据与多分区写入 |
| `tests/preprocess/test_partition.py` | METIS 分区、全局 DOF 与交换模式 |
| `tests/preprocess/test_pml.py` | PML 区域和阻尼单调性 |
| `tests/preprocess/test_pml_cpml.py` | C-PML 面剖面与参数尺度 |
| `tests/preprocess/test_recording_map.py` | 记录节点映射与 PML 排除 |
| `tests/preprocess/test_source_locator.py` | 地表/埋藏源、插值权重与 PML 排除 |
| `tests/preprocess/test_stf_evaluator.py` | STF 时间轴、Ricker 与步进函数 |
| `tests/preprocess/test_topology_reader.py` | 拓扑 schema、方向约定与错误文件 |
| `tests/test_analytical_compare.py` | 解析比较、尺度拟合、接收点选择 |
| `tests/test_attenuation_injection.py` | Qμ/Qκ 独立拟合、SLS 注入、模量校正与弹性极限 |
| `tests/test_finite_q_propagation.py` | SLS 解析传递函数、门限与两种 record schema 读取 |
| `tests/test_sls_memory.py` | 应变驱动记忆变量、稳态、体积/偏量独立性 |
| `tests/test_waveform_validation.py` | 解析算例门限和三倍幅值错误回归 |
| `tests/tools/test_gmsh_to_hdf5.py` | GMSH 拓扑转换、方向、CSR 与 HDF5 |
| `tests/tools/test_gmsh_to_hdf5_integration.py` | 四单元完整转换和文件往返 |
| `tests/test_check_sem_consistency.py` | 配置、网格与震源一致性 |
| `tests/test_lamb_reference_sampling.py` | 半空间理论解采样与收敛 |
| `tests/test_sem_depth_comparison.py` | 埋深对照与幅值差异 |
| `tests/test_stokes_reference.py` | 全空间近场积分与传播延迟 |

运行命令：

```bash
.venv/bin/python -m pytest tests -q
GF_RUN_CPP_PREPROCESS_SMOKE=1 .venv/bin/python -m pytest \
  tests/preprocess/test_cpp_preprocess_smoke.py -q
```

### C++/CUDA：有限 Q 测试已纳入常规 CTest

| 文件 | 数量 | 覆盖内容 |
| --- | ---: | --- |
| `tests/test_gll.cpp` | 11 | GLL 点、权重、导数与插值 |
| `tests/test_element.cpp` | 3 | CPU 单元残差、刚体运动与均匀应变 |
| `tests/test_element_cuda.cu` | 4 | N=3/N=5 CUDA–CPU 残差、刚体平移和 C-PML 单步状态对照 |
| `tests/test_newmark.cpp` | 3 | Newmark 预测、校正与能量守恒 |
| `tests/test_pml.cpp` | 11 | 阻尼、C-PML 索引、记忆变量更新 |
| `tests/test_source.cpp` | 3 | 点力定位、力守恒、多单元分配 |
| `tests/test_sls.cpp` | 6 | SLS 常量、索引、系数与无衰减极限 |
| `tests/test_sls_finite_q.cpp` | 3 | SPECFEM Qμ=20 剪切、Qκ=10 体积与时间步细化 |
| `tests/test_io.cpp` | 2 | 分区与配置 HDF5 往返 |
| `tests/test_restart.cpp` | 1 | C-PML 运行态 HDF5 重启往返 |
| `tests/test_record*.cpp` | 3 | Release 紧凑应变、Debug 全域四类动态字段、无压缩与 float32 |
| `tests/test_assembly.cpp` | 8 | 全局装配、震源 RHS、scatter/gather |
| `tests/test_exchange.cpp` | 3 | MPI halo、累加与空模式 |
| `tests/test_integration.cpp` | 3 | 单单元正演、刚体残差与 PML 阻尼 |
| `tests/test_postprocess_tile.cpp` | 8 | tensor 布局、独立计数与 tile schema |

CTest 计数规则如下。postprocess 的 8 个 Catch2 case 由一个稳定入口运行，record 测试另有一个
fixture 准备项，因此注册数与逻辑 case 数不同。有限 Q 的 3 个本构用例已注册。

```bash
ctest --test-dir build-debug --output-on-failure
cmake --build build-debug --target test_sls_finite_q
build-debug/tests/test_sls_finite_q --reporter compact
```

## 代表性参数组合

三个主算例固定使用 `N=4`、`output_dt_s=0.01`、三个力方向和不压缩 HDF5。其余参数按验证
目标选择，不在每个模型上重复所有后端。

| 算例 | 代表参数 | 默认求解器 | 证明内容 | 自动门限 |
| --- | --- | --- | --- | --- |
| `halfspace` | 22×22×11；1 Hz；278 m 埋源；Q=1e9；自由表面 | SLS CPU+MPI，16 ranks | SLS 弹性极限下的自由表面主体波、幅值、三方向张量 | 0–2 s：corr≥0.98，拟合 L2≤0.10，scale∈[0.8,1.2] |
| `layer` | 22×22×11；1 Hz；500 m 界面对齐；278 m 埋源；Q=1e9 | elastic CPU+MPI，16 ranks | 层状材料、界面、MPI 正演与 PyFK 一致性 | 0–2 s：corr≥0.98，拟合 L2≤0.20，scale∈[0.8,1.2] |
| `fullspace-cubic` | 18³；1 Hz；全六面 PML；8 s；Q=1e9 | elastic CUDA | 全空间传播、PML、CUDA 和 Stokes 解析解 | corr≥0.80，scale∈[0.8,1.2]；0.80–0.95 记为相关性警告，原因需另行验证 |

选择理由：

- 物理后端不是新的物理模型。CPU–CUDA 只需在同一个 `fullspace-cubic` 输入上比较，避免在
  半空间和层状模型上重复六种 solver 组合。
- 三个力方向用于生成完整 Green 张量；CPU–CUDA 数值一致性只比较 x 方向最接近 4 s 和 7 s 的快照，
  因为另外两个方向已经由解析解算例覆盖。
- Q=1e9 用于严格弹性极限；有限 Q 使用 SPECFEM 参数独立验证 Qμ=20 剪切和 Qκ=10 体积响应。
  `finite-q-propagation` 再用 Qμ=20/Qκ→∞ 验证 1–2 个 S 波长传播后的解析振幅衰减与相位
  色散；弹性对照抵消共同的网格/PML 误差。
- `float32` 是生产记录格式；float64 的格式与往返由单元测试覆盖，不重复整套大算例。

主算例入口：

```bash
bash scripts/run_all_examples.sh
bash scripts/run_all_examples.sh --case halfspace
bash scripts/run_all_examples.sh --case layer
bash scripts/run_all_examples.sh --case fullspace
```

`halfspace`、`layer` 和 `layer-shallow-source` 的 `compare.sh` 都复用
`examples/_shared/verify_waveform.py`。该检查读取比较结果 NPZ，并以退出码同时约束相关系数、
尺度不变 L2 和绝对幅值；其中 `scale` 统一定义为 `SEM = scale × reference`。因此主脚本的
PASS 不再只表示流程运行成功。

## 专项算例

大型半空间采用 50×50×25 个 1 km 单元，记录 10 s，输出间隔 0.05 s。
[均匀介质](../examples/halfspace-50x50x25/README.md)默认埋深 1 km，
[层状介质](../examples/layered-50x50x25/README.md)默认埋深 100 m。
跨模型比较时两组均取 100 m，避免震源位于层界面。复用波场前核对埋深、时长和采样间隔。

| 算例 | 何时运行 | 与主算例的差异 | 检查目标 |
| --- | --- | --- | --- |
| `layer-shallow-source` | 修改震源定位/插值时 | 仅把层状模型震源改为 100 m | 浅部非 GLL 点埋源有效；主体波与 PyFK 一致 |
| `layer-surface-source-cpp` | 修改 C++ 预处理或地表源时 | C++ 以 `source_z_m = -1.0` 选择自由表面 | 地表源定位及 C++ 全流程 |
| `fullspace-expanded` | 修改 PML 或边界时 | 28 km 域、28³、5 km PML | 与 18 km、40 km 域按相同源距复测边界影响 |
| `fullspace-40cube` | 核对远场或扩大边界距离时 | 40 km 域、40³、5 km PML | 对照同源距的回波前波形，单独报告晚期误差 |
| `finite-q-propagation` | 修改 SLS、衰减预处理或 record schema 时 | 20×14×14；1 Hz；Qμ=20/Qκ→∞；y 力沿 x 传播 | 对照解析复波数检查振幅和相位 |
| `meshsize/fullspace*` | 修改离散或开展收敛研究时 | 18³/20³/22³/24³/28³，共用 64 固定物理点 | 分辨率变化与边界误差分离；28³ 为常规研究上限 |

GPU 测试需要可访问的 CUDA 设备，MPI 测试需要可启动多个进程。若缺少设备导致跳过，应单独记录。

专项命令：

```bash
bash examples/layer-shallow-source/compare.sh
bash examples/layer-surface-source-cpp/run.sh
bash examples/layer-surface-source-cpp/compare_theory.sh
bash examples/fullspace-expanded/compare.sh
bash examples/finite-q-propagation/run.sh auto
bash examples/meshsize/run_study.sh
```

### 全空间 Stokes 参考解时间收敛

`fullspace-40cube` 的输出间隔为 50 ms，而正演时间步约为 16.667 ms。参考解验证必须保留
solver-grid STF，并在内部时间步 `50/R ms` 上计算，再抽取回 SEM 输出时刻。测试同时比较
旧的输出步长参考解与分段线性 STF 的高精度参考解，避免把参考解时间误差归因于 SEM。

```bash
python examples/fullspace-40cube/check_reference_convergence.py
```

可通过 `--output PATH` 将指标写入临时目录，避免生成仓库内结果文件。

测试使用 1、2、4、8、16、32、64、128 倍细化；连续级别变化不超过 0.2%，且最高级别与
同一分段线性模型的直接积分结果差异不超过 0.05% 时通过。检查 40³ 时需先完成正演和
后处理，默认结果写入 `examples/fullspace-40cube/reference_convergence.csv`。
