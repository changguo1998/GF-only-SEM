# 正演专项算例

六份 C++ 设置只用于设计正演对照，尚未生成网格或执行计算。每份点力配置单独定义
`gf::get_config()`，不能同时链接。周期平面波只定义参数，不能作为点力配置使用。

## 算例与对照

| 编号 | 配置 | 设置与目的 |
| ---: | --- | --- |
| 1 | [周期平面波](periodic/config_user.cpp) | 15 km 立方体，三轴周期。分别检查 P 波、S 波的空间和时间收敛性。 |
| 2 | [有限 Q 纵波](finite-q-p/config_user.cpp) | 30×22×22 个 1 km 单元，六面吸收。沿 x 加力，比较体积衰减与弹性基线。 |
| 3 | [弹性分层](loh1/config_user.cpp) | 50×50×30 个 500 m 单元，顶部自由。震源埋深 2 km，波穿过 1 km 深的界面。 |
| 4 | [黏弹性分层](loh3/config_user.cpp) | 与弹性分层共用网格和点力，改变分层剪切衰减，检查振幅及相位变化。 |
| 5 | [掠入射](grazing/config_user.cpp) | 14×50×40 个 1 km 单元，六面吸收。横向物理宽度仅 4 km，突出侧边界反射。 |
| 6 | [扩域对照](expanded/config_user.cpp) | 只将 x 方向扩至 50 个单元，保持震源居中，按相对震源坐标对齐波形。 |

[公共设置](benchmark.hpp)采用四阶谱元。均匀介质的纵波速度、横波速度和密度分别为
5000 m/s、3000 m/s 和 2700 kg/m³。五组点力采用[同一震源时间函数](point_force.hpp)，
主频 1 Hz，峰值时刻 1.2 s，持续记录 6 s，每个吸收面设五层 C-PML。
力方向在正演时选择。位移或速度对照需使用 Debug 波场。

## 如何比较

1. **周期平面波**。参考 [SeisSol](https://seissol.readthedocs.io/en/latest/initial-condition.html)。
   对每个模态按位移 A cos（kx − ωt）及其时间导数初始化，k 为有符号模态数乘以
   2π/L，ω 为波速乘以 |k|。P 波沿正 x 传播，S 波沿负 x 传播。固定最小时间步细化网格，
   再固定最细网格减小时间步，逐分量比较全场 L1、L2、L∞ 误差。
   当前接口缺少周期边界、解析初始场和直接指定求解步长的入口。
1. **有限 Q 纵波**。在正 x 轴距源 5 km、10 km 处比较纵向位移，
   对照弹性与有限 Q 两次传播的远近点频谱比。参考解应使用包含近场项的纵向点力解。
   仅启用体积损耗，Qκ 为 20，Qμ 取无衰减标记。Qκ 与纵波 Qp 含义不同。
1. **分层对照**。参照 [LOH.1](https://seissol.readthedocs.io/en/latest/pointsource.html)
   和 [LOH.3](https://steveday.sdsu.edu/BASINS/Final_Report_1A02.pdf#page=10)。
   两组均用垂直点力，比较地表水平距离 1、3、5 km 处的速度与同源、同介质的 FK 参考解。
   介质界面节点按上层赋值。黏弹性组上、下层 Qμ 分别为 40、69.3，体积无衰减，
   参考频率 2.5 Hz。这里替换了原基准的矩张量源，不能直接套用原始参考波形。
1. **掠入射与扩域**。参考 [Komatitsch 与 Martin 的薄域试验](https://specfem.org/komatitsch.free.fr/published_papers/geophysics_CPML_2007_elastic_typos_fixed.pdf#page=6)。
   分别沿 y 和 z 加力，沿正 y 方向距源 5、10、15 km 取样。先核对直达波，
   再用两域差值的峰值除以扩域直达波峰值。只使用扩域最早可能回波之前的时间窗。

## 衰减参数的适用范围

[现有 C++ 接口](../../preprocess/include/gf_config.h)没有 Q 字段。
两份黏弹性配置中的 `Attenuation` 只记录目标参数，预处理不会自动写入 SLS 数据。
分层模型还需按深度赋值。缺少对应衰减数据时不能将结果作为有限 Q 验证。
