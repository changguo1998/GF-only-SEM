# 均匀半空间 Lamb 解析解验证

## 测试目的

验证自由表面、埋藏点力、三方向格林张量、主体波形和绝对幅值。

## 测试方法

完成预处理、三方向正演与 MPI 后处理后，比较位移张量和 Lamb 解。主体波按[主算例门限](../../testing.md)判定。Debug 与 Release 对照见[后端报告](../06-consistency/backend.md)。

## 参数选择

- 网格/模型：22×22×11、10×10×5 km、N=4，`vp=5000 m/s`、`vs=3000 m/s`、
  `rho=2700 kg/m³`。
- 震源：深度 278 m，1 Hz Ricker、峰值时刻 1 s；Qμ=Qκ=1e9。
- 解析比较点：震中距 500 m；主波窗 `[0,2) s`。
- 多点检查：10 个固定地表点，距离 0.5–1.5 km，覆盖正负 x/y 和对角方向。

## 测试结论

- 当前 1 Hz Debug 产物对 Lamb：相关系数 0.999792、SEM/参考 scale 1.007655、拟合 L2
  0.020396，三个门限全部通过。
- 10 点当前结果：0–2 s 平均相关系数 0.9999、平均拟合 L2 0.0171；0–5 s 为
  0.9992/0.0320。最远 1.5 km 点全时段拟合 L2 为 0.0756，仍可观察到晚期边界影响。

入口：`bash examples/halfspace/compare.sh`；Debug 使用
`GF_BIN_DIR=$PWD/bin-debug bash examples/halfspace/compare.sh`。
