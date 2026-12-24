# 断点续算与状态恢复

## 测试目的

验证 `--resume` 不仅恢复位移、速度、加速度，还恢复 C-PML 和有限 Q SLS 的运行态，且
拒绝不完整或与当前模型不兼容的 restart 文件。

## 测试方法

Catch2 单元测试分别写入包含主状态、C-PML 四组数组及 SLS 衰减两组数组的 restart HDF5，
读回后逐数组与 `step`/`time_s` 属性比较，并验证删除任一必要 dataset 后读取器抛出异常。
CUDA 路径在写 restart 前执行设备到主机的 C-PML/SLS 状态复制。端到端自动化回归
[`tests/test_restart_trajectory.py`](../../../tests/test_restart_trajectory.py) 在含 C-PML 与
有限 Q SLS 的小网格上对比连续运行与中途检查点恢复运行（`--resume`）的全部后续快照。

## 参数选择

- Catch2 单元测试：2 个节点合成状态，C-PML（`pml_displ_old/new`、`rmemory_displ`、
  `rmemory_strain`）与 SLS（`rmemory_sls`、`sls_strain_old`）均使用非零已知值；入口为
  CTest 中的 `Restart round-trip preserves C-PML state` 和
  `Restart round-trip preserves SLS attenuation state`。
- 端到端轨迹差分：6³ 网格（N=2）、全六面 2 层 C-PML、3 机制 SLS（$Q\_\\mu=Q\_\\kappa=20$）、
  2 Hz Ricker 点力，覆盖弹性/黏弹性 × CPU-MPI/CUDA 及 FP32 Debug/Release、FP64 Debug。

## 测试结论

- 当前 Debug CTest（FP32 与 FP64）的两项 restart 用例均通过：完整 C-PML 与 SLS 衰减状态可无损往返，缺项会被拒绝；`step` 与 `time_s` 属性均已核验。
- 修复两处隐藏缺陷：
  - `RestartWriter::write` 原先接收 `gf::Real time_s` 并按 `H5T_NATIVE_DOUBLE` 写入，在默认 FP32 下存在 4 字节栈越界读；现改为 `double time_s`。
  - 全局 DOF 模式下写盘/恢复原先混用单元局部 `part.pml_damping` 与节点级 `rank_node_damping`；现已统一为节点级数组并校验长度。
- 2026-12-23 新增自动化端到端轨迹差分测试 [`tests/test_restart_trajectory.py`](../../../tests/test_restart_trajectory.py)（6³ 网格、全六面 C-PML、$Q\_\\mu=Q\_\\kappa=20$ 三机制 SLS、2 Hz Ricker 点力，途中写入检查点后删除旧快照并执行 `--resume`，逐场比较全部恢复后快照）：

| 构建组合 | 弹性 MPI | 黏弹性 MPI | 弹性 CUDA | 黏弹性 CUDA |
| --- | ---: | ---: | ---: | ---: |
| FP32 Debug | `0.0`（逐位一致） | `0.0`（逐位一致） | `2.25e-7` | `1.83e-7` |
| FP32 Release | `0.0`（逐位一致） | `0.0`（逐位一致） | `2.02e-7` | `1.22e-7` |
| FP64 Debug | `0.0`（逐位一致） | `0.0`（逐位一致） | `4.24e-16` | `9.73e-16` |

表中数值为恢复运行相对连续运行的最差相对 L2。CPU-MPI 在全部三种构建下逐位一致；CUDA 微小差异来自浮点 `atomicAdd` 归约顺序非确定性。
