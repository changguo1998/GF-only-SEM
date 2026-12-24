# 求解后端与编译模式一致性

## 测试目的

确认同一离散模型上 CPU-MPI、单 GPU CUDA 与单卡 `*_mpi_cuda` 自动降维路径在弹性与
黏弹性 SLS 推进、全局 DOF 装配、共享节点处理和 C-PML 更新中给出一致的数值结果。

## 测试方法

- 弹性：在 `fullspace-cubic`（18³）上运行 CPU-MPI-16、单 GPU CUDA 及 MPI+CUDA-2（单卡
  自动降为 `effective_nprocs=1`）的 x 向点力，按坐标对齐 4 s 和 7 s 附近的应变快照，
  计算相对 L2 与 Pearson 相关系数。
- 黏弹性 SLS：在 `finite-q-propagation`（26×22×22）上运行 CPU-MPI-2、单 GPU CUDA 及
  MPI+CUDA-2 的 y 向点力，对比末帧位移与应变，并复核横波频谱比验收门限。

## 参数选择

- 弹性：均匀全空间 18³、N=4、全六面 C-PML、`output_dt_s=0.05 s`、8 s、x 向力；
  同一 `config.h5`、STF、网格与 partition；门限 `rel_l2 < 0.01`、`corr > 0.999`。
- 黏弹性 SLS：26×22×22、N=4、$Q\_\\mu=20$、$Q\_\\kappa=10^9$、y 向力、FP32 Debug；
  频谱比门限：振幅相对误差 ≤ 12%、相位误差 ≤ 0.11 rad。

## 测试结论

2026-12-23 完成复测（单卡 RTX 5060 Ti；`fullspace-cubic` 18³、`output_dt_s=0.05 s`、8 s、x 向力，共同节点 `n_common=35,937`；判据 `rel_l2 < 0.01`、`corr > 0.999`）：

| 精度与对照 | 时刻（步号） | 相对 L2 | 相关系数 | 最大绝对差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| FP32 MPI-16 vs CUDA | 4 s（240） | `8.42e-6` | `0.999999999965` | `4.04e-3` | 通过 |
| FP32 MPI-16 vs CUDA | 7 s（420） | `2.92e-3` | `0.999995744022` | `9.52e-3` | 通过 |
| FP32 MPI+CUDA-2 vs CUDA | 4 s（240） | `7.71e-6` | `0.999999999970` | `1.09e-3` | 通过 |
| FP32 MPI+CUDA-2 vs CUDA | 7 s（420） | `1.40e-3` | `0.999999019594` | `9.52e-4` | 通过 |
| FP64 MPI-16 vs CUDA | 4 s（240） | `7.60e-13` | `1.000000000000` | `1.86e-9` | 通过 |
| FP64 MPI-16 vs CUDA | 7 s（420） | `2.63e-10` | `1.000000000000` | `1.86e-9` | 通过 |

7 s 时刻主体波已被 C-PML 吸收，应变范数极小，因此 FP32 相对差异高于 4 s 时刻。

另补充黏弹性 SLS 跨后端对照（`finite-q-propagation`，26×22×22、$Q\_\\mu=20$、$Q\_\\kappa=10^9$、y 向力、FP32 Debug，末帧步号 270，`n_common=831,705`）：

- CUDA 与 2 进程 CPU-MPI 的横波频谱比检查均通过（0.75 / 0.875 / 1.0 Hz 最大振幅误差 `1.56%` ≤ 12%，最大相位误差 `0.0285 rad` ≤ 0.11 rad）。
- 黏弹性 MPI-2 vs CUDA：位移 `rel_l2 = 7.09e-7`、应变 `rel_l2 = 3.92e-6`（`corr ≥ 0.999999999992`）。
- 黏弹性 MPI+CUDA-2 vs CUDA：位移 `rel_l2 = 7.07e-7`、应变 `rel_l2 = 3.91e-6`（`corr ≥ 0.999999999992`）。
- 弹性 MPI-2 vs CUDA：位移 `rel_l2 = 1.12e-6`、应变 `rel_l2 = 5.76e-6`（`corr ≥ 0.999999999983`）。

注：当前主机仅有一张 GPU（`n_devices=1`），`*_mpi_cuda` 的 2 进程运行实际验证了其编译链接与自动降为单卡（`effective_nprocs=1`）的路径；多卡 MPI+CUDA halo 交换仍需在 ≥2 GPU 环境下验证。

## 坐标对齐与编译模式

两后端节点编号不同。
`examples/fullspace-cubic/compare_solvers.py` 按取整后的物理坐标匹配公共节点，
对齐六分量应变后以 CUDA 范数归一化差值。进程间按全局节点编号交换所有共用节点，
共享阻尼取全局单元编号最大者的值。应变模板只计算一次节点偏移，避免越界读取。

均匀半空间的编译模式对照另行比较共同输出。

- 确定性 CPU-MPI 的均匀半空间 Release/Debug 对照中，16 个 tile、112 个共同 dataset、
  874,508,416 个值逐位一致，最大绝对差为 0；Debug 仅增加位移、速度、加速度张量。
- 独立运行的 FP32 CUDA Release 与 Debug `field/greens_tensor` 受 GPU `atomicAdd`
  浮点归约顺序非确定性影响，全局相对 L2 差异为 `4.56e-6–1.13e-5`（见
  [`results/precision/README.md`](../../../results/precision/README.md)）。
