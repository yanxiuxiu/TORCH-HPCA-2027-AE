# 热仿真图复绘

在仓库根目录执行。复绘只读已归档数据，不启动 HotSpot（温度模拟器）。

```bash
python -m pip install -r thermal_tools/requirements.txt
python fig15_experiment/scripts/redraw.py
python fig16_experiment/scripts/redraw.py
python fig17_experiment/scripts/redraw.py
python thermal_tools/verify.py
```

需要 Python 3.10+ 与 Ghostscript（Ubuntu/Debian 软件包名为 `ghostscript`）。复绘输出在各实验目录的 `outputs/`，含与论文同名的 PDF 和 PNG 预览。已有 Calibri 时可传入 `--font-dir` 指定含 `calibri.ttf` 和 `calibrib.ttf` 的目录；否则选用可用的替代字体。论文实际使用的 PDF 已存于各实验的 `figures/`，无须先复绘。

可给三条复绘命令指定同一个 `--output /path/to/output`，再运行 `python thermal_tools/verify.py --rendered /path/to/output`。核对包含 Fig.15 两幅热图的数值极值、Fig.15(b)/Fig.16 的 32 个基准点、Fig.17 轨迹统计和所有 PDF 标注。复绘使用已归档的模拟结果，不启动 HotSpot；复算入口在各实验说明中。
