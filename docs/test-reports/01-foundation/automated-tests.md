# 自动化单元与组件测试

## 测试目的

验证几何、预处理、SLS、C-PML、MPI 交换、CUDA 单元核、HDF5 I/O、record、后处理和
Green 函数查询的局部不变量，为端到端测试提供快速回归基线。

## 测试方法

Python 与 CTest 分别记录最近一次有完整统计的运行。断言失败或非预期退出均视为失败。CUDA 和 MPI 用例需要可用的 GPU 与 MPI 运行环境。

## 参数选择

- Python：整个 `tests/`，包括 Debug 全域有限 Q record 读取、`test_restart_trajectory.py`
  连续与恢复轨迹差分、精确界面点源定位、分层参考解源深覆盖、`test_zoeppritz_interface.py`
  （Zoeppritz 解析与 CUDA 斜入射波型转换回归）、扩展后的 `test_finite_q_propagation.py`
  （纵波传递函数与 SLS 全波形门限）及可选 C++ 预处理烟雾测试。
- C++：`DEBUG=ON`、CUDA 后端、该次运行的 70 个 CTest 注册项（含 C-PML 与 SLS restart 用例）。
- CUDA 单元核覆盖 N=3/N=5、刚体平移和 C-PML 单步 CPU 对照。
- MPI 覆盖 halo 传输与 CG-SEM 累加。

## 测试结论

- Python（2026-12-24）：启用 `GF_RUN_CPP_PREPROCESS_SMOKE=1` 时 325 项全部通过（0 跳过）；
  默认模式 323 项通过、2 项 C++ 预处理烟雾测试按设计跳过。
- CTest（2026-12-24）：70/70 通过（`test_postprocess_tile` 未设置 `GF_TILE_PATH` 按设计跳过），
  最终退出码为 0。
- 测试证明当前局部逻辑和已注册组件回归通过；不替代大模型解析解和性能测试。

详细用例清单见 [`docs/testing.md`](../../testing.md)。
