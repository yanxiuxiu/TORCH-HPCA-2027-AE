# Fig.15 — MZM 温度波动

[论文 PDF](figures/exp_temp_fluctuations_Compressed_ae.pdf) · [预览](figures/exp_temp_fluctuations_Compressed_ae.png) · [复绘环境](../thermal_tools/README.md)

这版用稳定的 **0.25 mm 扩散板**（两档 Tile）。热网格为 256×256；图上的 256×256 / 512×512 指 **Tile**，不是网格。图上的 **B=16 / B=128** 是论文标签；JSON 中 `batch=256 / 512` 是相对输入时序 ID。

- (a) 固定每个 C 核的算力。同构和 Hetero 2×2 复用 (b)；2×3 和 3×3 每个 M 核 9 W，每个 C 核在 7 W / 30 W 间随电 GEMM 切换，无单列通信功耗。
- (b) 固定总算力，32 根柱与 Fig.16 的 1R 数据对应。按工况使用相同的原生 Code / Method 2 时序，光学层和模拟层各自保持时间平均功耗。对流热阻按工况分别标定；从匹配的平均功耗稳态起算十层，基准全芯片峰温约 120 °C。
- (c)(d) 对应 (b) 的 OPT-175B、B=16、512×512 Tile。在末层内逐个 MZM 网格点求时域峰峰值，再在中心 2×2 个芯片的候选点中取最大值。同构 **3.0870 K**、Hetero 2×2 **0.3703 K**；图中显示 **3.09 K**、**0.37 K**。零基行列分别为 (118,137)、(96,74)，原点为左上角。热图着色覆盖整个光学层，标注只在指定 MZM 区取最大值。

[柱值和参数](reference/bars.json) 包含 64 根柱的对流热阻（K/W）、峰温（°C）、末层时长（ms）、峰峰值（K）和位置。[同构](reference/map_hom.npz)和 [Hetero 2×2](reference/map_2x2.npz) 网格各包含 `grid`（光学层 256×256 峰峰值，K）、`roi`（MZM 区域的一维索引）和 `idx`（最大波动点）；[geometry.json](reference/geometry.json) 是热图的几何标注。

从仓库根目录运行 `python fig15_experiment/scripts/redraw.py`，可从数值数据复绘两组柱图和两幅空间热图。构建[共享求解环境](../thermal_tools/simulation/README.md)后，脚本默认从仓库读取版图、功耗基和 Code / Method 2 时序。逐工况复算示例：

```bash
python fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout hom --map
python fig15_experiment/scripts/simulate.py --tile 512 --model OPT175B --batch 16 --layout 2x2 --map
python fig15_experiment/scripts/simulate.py --panel a --tile 256 --model GPT76B --batch 128 --layout 3x3
```

支持两档 Tile、两种模型、B=16/B=128 和四种布局。求解使用最终标定热阻，重算热网络、稳态初温、瞬态全芯片峰温和末层 MZM 峰峰值；`--map` 另复算整张热图。脚本不重新搜索标定热阻。
