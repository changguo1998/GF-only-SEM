# 测试与验证方案

从改动范围选择检查，先验证局部逻辑，再运行受影响的完整算例。结果与适用范围见[测试结论索引](test-reports/README.md)。

## 测试分层

涉及正演计算精度时，分别以默认单精度（`GF_DOUBLE_PRECISION=OFF`）和双精度（`ON`） 构建并执行相同的正演测试。比较波场时固定网格、时间步、物理参数与记录格式。建议输出 FP64 快照，避免额外的写盘舍入。两种精度的构建目录可以分开，但同一构建模式共用可执行文件目录，切换前需确认实际执行的版本。

[算例总览](../examples/README.md)列出各组对照时需要固定的条件。
[专项算例](../examples/forward-benchmarks/README.md)中的五项点力正演可单独执行，周期平面波支持单进程 CPU、MPI 和单卡 CUDA。

| 层级 | 内容 | 运行时机 | 判定方式 |
| --- | --- | --- | --- |
| L0 | Python/C++ 单元测试 | 每次修改 | 断言全部通过 |
| L1 | 小规模组件集成 | 每次构建或 CI | HDF5 往返、单元正演、MPI halo、CUDA 单元残差 |
| L2 | 三个主算例 | 定期或发布前 | 解析解/半解析解门限与后端一致性 |
| L3 | 浅源、地表源、扩域、网格研究 | 相关改动或专项研究 | 固定参数对照，不作为日常回归 |

## 正演基准与周期平面波验证

1. [非周期基准](../results/forward-baseline/README.md)保存了改动前 20 个单卡算例的固定坐标波形、参数及参考解对照。该归档保留材料界面修正前的结果。
1. [PyFK 参考解复核](../results/forward-baseline/recheck_fk.sh)使用原始正演采样重算六例共 29 个测点，检查时间采样、波数积分截断、地表源外推和 LOH.3 的波速参考频率。该流程不执行正演，不能代替非周期回归。
1. [三机制 SLS 波形对照](../results/sls/README.md)使用 SeisCL 和 PyFK 复核六组共 16 个测点，并固化纵波频谱比门限（振幅相对误差 `≤10%`、相位误差 `≤0.10 rad`）与 SLS 全波形门限（相对 L2 `≤2%`、`scale ∈ [0.98, 1.02]`、`corr ≥ 0.999`）。[收敛诊断脚本](../results/sls/convergence.py)及 [`convergence.csv`](../results/sls/convergence.csv) 补充 5/7/10 层 C-PML 扫描、时间步/厚度/空间分解和 `34×34×15` 半空间扩域定位。
1. [周期平面波短时检查](../examples/forward-benchmarks/README.md#%E5%91%A8%E6%9C%9F%E5%B9%B3%E9%9D%A2%E6%B3%A2)覆盖单进程 CPU、双进程和三进程 MPI、单卡 CUDA。2026 年 12 月 21 日，12³ 个四阶单元的 0.1 s 检查通过。周期节点去重后，末帧 P、S 波位移相对 L2 分别为 0.00996% 和 0.04608%。
1. [周期平面波收敛报告](../results/periodic/README.md)记录 10 个单卡算例，验证 15 秒末帧位移的二阶时间收敛。
1. [网格加密复核](../results/refinement/README.md)包含 24 组周期平面波和 3 组大型分层正演。前者用时间外推和独立模态解分离空间误差，后者固定时间步比较顶层 1、2、4 层单元。复现历史空间收敛阶时使用双精度。报告末尾提供归档数据复核命令。两组均只记录误差，不设停测阈值。
1. [水平加密与吸收层对照](../results/boundary/README.md)新增 14 次正演，复用顶层四单元结果。均匀与分层模型均比较水平间距，该批吸收层厚度对照采用均匀模型。
1. [弹性波五项复核](../results/elastic/README.md)补充分层吸收边界、固定测点全空间、正入射界面测试，以及波速+密度跳变的斜入射 P-SV/SH 波型转换与超临界渐逝透射 Zoeppritz 验证（[`zoeppritz.py`](../results/elastic/zoeppritz.py)、[`zoeppritz.csv`](../results/elastic/zoeppritz.csv)），并复用均匀和分层半空间波形。报告提供 97 条基础指标的离线复核命令。

### 非周期回归的两轮对照

1. [默认单精度复测](../results/precision/README.md)覆盖全部 20 例。按算例、求解器和加力方向匹配双精度记录，比较位移、速度和加速度。2026 年 12 月 23 日补充三个主算例的共享节点应变与格林函数后处理回归（见[greenfun.csv](../results/precision/greenfun.csv)），Release 与 Debug 的 FP32 相对 FP64 `field/greens_tensor` 相对 L2 差异均 ≤ `8.08×10⁻⁶`。
1. 材料界面专项仅选取 8 例。[材料界面回归](../results/interface/README.md)沿用原基准的输入、采样坐标、比较时间窗及参考解，覆盖六个分层模型和两个均匀模型。先用独立参考波形计算物理误差，再用原基准检查四个场量的变化。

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
| `tests/test_finite_q_propagation.py` | SLS 横波与纵波解析传递函数、频谱比与全波形验收门限及两种 record schema 读取 |
| `tests/test_zoeppritz_interface.py` | Zoeppritz 解析反射/透射系数、能量守恒、临界角后渐逝波与 CUDA 斜入射波型转换端到端回归 |
| `tests/test_sls_memory.py` | 应变驱动记忆变量、稳态、体积/偏量独立性 |
| `tests/test_restart_trajectory.py` | C-PML 与有限 Q SLS 下 CPU-MPI/CUDA 连续运行与 `--resume` 轨迹差分 |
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
| `tests/test_restart.cpp` | 2 | C-PML 与 SLS 衰减运行态 HDF5 往返、`step`/`time_s` 及缺项校验 |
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
| `finite-q-propagation` | 修改 SLS、衰减预处理或 record schema 时 | 26×22×22；1 Hz；Qμ=20/Qκ→∞；y 力沿 x 传播 | 对照解析复波数检查振幅和相位 |
| `meshsize/fullspace*` | 修改离散或开展收敛研究时 | 18³/20³/22³/24³/28³，共用 64 个目标点，实际取最近 GLL 节点 | 分辨率变化与边界误差分离；28³ 为常规研究上限 |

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
