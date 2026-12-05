# Fig.16 — 散热敏感性

[论文 PDF](figures/exp_cooling_sensitivity_ae.pdf) · [预览](figures/exp_cooling_sensitivity_ae.png) · [复绘环境](../thermal_tools/README.md)

每种 Tile、模型、论文批标签与布局有自己的基准对流热阻 `R0`（1R 全芯片峰温约 120 °C），与 Fig.15(b) 一致。改变散热档位时功耗时序与其他封装参数保持不变，在新热阻下重新求稳态初温。120 °C 只用于标定 1R，较弱散热档可以超过 120 °C。每个子图使用独立的对数纵轴。

- 正文画七档：0.25R、0.5R、0.75R、1R、1.25R、1.5R、2R。
- [points.json](reference/points.json) 还记录 0.125R、4R、8R，共 32 个工况 × 10 档；三档扩展数据不画进正式图。
- 对 8 个工况取等权平均：2R 相对 0.25R，MZM 峰峰值增量为同构 **+0.2678 K**、Hetero 2×2 **+0.3018 K**。这是端点变化量，不是绝对波动。
- [independent_axes.csv](reference/independent_axes.csv) 记录正式图的纵轴范围与刻度；`batch` 为与 Fig.15 一致的相对时序 ID。

从仓库根目录运行 `python fig16_experiment/scripts/redraw.py` 可复绘。逐工况复算所需的网格输入与时序由作者留存。按[共享热求解环境](../thermal_tools/simulation/README.md)的路径说明设置输入后，例如：

```bash
python fig16_experiment/scripts/simulate.py --tile 256 --model GPT76B --batch 128 --layout 2x3 --factor 2
```

`--factor` 支持十档，`--batch` 使用论文标签 16 或 128。脚本将复算峰温、MZM 波动和存档结果对照，不重新搜索基准热阻。
