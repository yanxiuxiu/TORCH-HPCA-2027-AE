# Fig.15–16 共享热仿真

复算入口见 [Fig.15](../../fig15_experiment/README.md) 和 [Fig.16](../../fig16_experiment/README.md)。此目录包含求解器及复算入口。精确回放另需作者留存的热网格输入和原生功耗时序，公开仓库不包含它们。B=16/B=128 映射到时序 ID 256/512；Tile 改变时不换时序。

```bash
python -m pip install -r thermal_tools/simulation/requirements.txt
make -C thermal_tools/simulation/solver -j4 SUPERLU=1 export
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

系统需要 GCC、Make、SuperLU、BLAS 和 Intel oneMKL 的 PARDISO（动态库 `libmkl_rt.so`）。Ubuntu 编译依赖为 `build-essential libsuperlu-dev libblas-dev`。`MKL_RT` 可指定 oneMKL 动态库绝对路径。SuperLU/BLAS 若安装在非系统位置，按实际路径覆盖 include 和 link 参数，例如：

```bash
make -C thermal_tools/simulation/solver SUPERLU=1 export \
  SLU_HEADER=/opt/solver/include \
  LIBS='-lm -L/opt/solver/lib -Wl,-rpath,/opt/solver/lib -lsuperlu -lblas'
```

C 源码随 [HotSpot 许可](solver/LICENSE)分发；不附带本地二进制或中间矩阵。求解器从版图和配置生成热阻-热容网络（RC network），用归档的平均功率重算稳态初温，再用移位解投影和原生算子时序计算温度。光学层、模拟层维持各自均值；2×3/3×3 的固定总算力工况在有电通信或 HBM 访问时叠加每核通信功率，二者重叠只加一次。`ΔT` 是 MZM 候选点中最大的单点峰峰值。复算使用归档 `R` 以检验标定后的温度与波动，不重新寻找基准热阻。

256×256 模型构建和投影较慢，建议先验证一例；整套复绘使用已归档的数据，不需要求解器、oneMKL 或原服务器。

### 复算所需的归档输入

向作者取得以下两个目录，放在本地（不提交至仓库），并通过 `--case-dir` 与 `--trace-dir` 传给各图的 `simulate.py`：

- `cases/`：八个 `<tile>_<layout>` 子目录，每个含 `wafer_hotspot.config`，`roi.npz`，以及 `inputs/` 中的层配置、版图、`steps.ptrace` 和归档的 `basis_<panel>.ptrace.gz`。
- `timing/`：四份压缩 CSV，一种模型 × 一种时序 ID 对应一份。包含 `dataset, qk_method, variant, lane, layer_id, global_start_us, global_end_us, active, layer_period_us, layer_start_us`，代码筛选 Code / Method 2。

如归档目录直接保存在此处，命令里的两项路径参数可省略（`cases/`、`timing/` 已被 Git 忽略）。只复绘不需要取得这些求解输入。
