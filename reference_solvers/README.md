# 三机制 SLS 参考解

[SeisCL](https://github.com/gfabieno/SeisCL/tree/3a52b6869c0042b225173504949dea8e4674472e) 用于均匀全空间，[PyFK 0.3.0](https://github.com/ziyixi/pyfk/tree/c7b24274e270d4f2207b5d0b15cd8796f377e152) 用于平坦分层半空间。上游分别采用 GPL-3.0、Apache-2.0，许可证保留在各自源码目录。主仓库仅保存脚本、补丁及验证记录。两份补丁独立计算模量。

## 复现

从项目根目录执行。需要 Git、C 编译器和已有的 `examples/layer/.venv`。本次使用 Python 3.9、NumPy 1.26.4、SciPy 1.13.1、Cython 0.29.37、cysignals 1.12.5、setuptools 82.0.1，以及 ObsPy 和 h5py。独立虚拟环境通过路径文件只读复用这些依赖，优先导入本地源码。只编译 PyFK CPU 扩展，SeisCL 直接使用解析模块。

```bash
bash reference_solvers/fetch.sh
bash reference_solvers/build.sh
OPENBLAS_NUM_THREADS=1 reference_solvers/.venv/bin/python -B reference_solvers/tests/check.py
```

下载脚本核对远端及提交后应用补丁，重复执行会跳过已应用的补丁。保留两份源码树的原始格式，仓库全量格式化时须排除这两个目录。编译器对上游生成的 C 代码提示 Xb 可能未初始化，原版也有此提示。PyFK 提示建议 dk 为 0.1～0.4，归档对照沿用 0.00625。

## 参数约定

1. 每种材料传入形状为（3，机制数）的时间数组，按行排列 `tau_sigma`、`tau_epsilon_mu`、`tau_epsilon_kappa`，单位为秒。参考频率用 Hz，速度取该频率下复模量实部对应的速度。无需 PyFK 原等效 Q 模式的 1 Hz 换算。弹性极限取三行相等。
1. [SeisCL 补丁](patches/SeisCL.patch)新增 `viscoelastic.sls_3d`，输入 SI 制相对坐标、采样点力及方向 0、1、2，返回（时间，测点，分量）数组。默认速度，位移选 `field="displacement"`。默认补零到两倍长度并取偶数，位移零频使用静态解，略去 Nyquist 分量。长尾需额外检查补零收敛。原入口的默认归一化保留。
1. [PyFK 补丁](patches/PyFK.patch)新增 `Config` 参数 `sls_times` 和 `sls_reference_hz`。时间数组增加原始层维度，源和观测位置插层时自动复制。沿用 km、km/s、g/cm³。在复频率路径更新纵横波数和界面复剪切模量。仅支持动态 CPU 点力，不传时间数组时沿用原等效 Q。调用见[验证脚本](tests/check.py)。

## 基础验证

| 编号 | 对照 | 结果 |
| ---: | --- | --- |
| 1 | 纯剪切、纯体积、联合衰减及弹性极限，各 102 个实频和 102 个复频采样 | 两套复模量对理论值最大相对差 4.49×10⁻¹⁶ |
| 2 | 全空间三方向点力，单个斜向测点，含近场项 | 对 Stokes 解的位移、速度相对 L2 最大分别为 1.80×10⁻¹⁵、2.33×10⁻¹⁴ |
| 3 | PyFK 的 SLS 弹性极限，埋深 278 米，归档半空间首个地表点，前 2.5 秒 | 对 Lamb 三分量位移相对 L2 为 0.1500% |
| 4 | 原 PyFK 模式，归档分层首点 | 修改前后相对归档波形的 L2 均为 0 |
| 5 | 双层有限 Q 插层检查 | 分层参数复制正确，输出有限且非零 |

原 SeisCL 对 1024 点震源的速度幅值为 Stokes 解的 1024 倍，新入口取消额外倍数。波形误差只记录。后续[有限 Q 传播对照](../results/sls/README.md)包含 LOH.3 点力版。
