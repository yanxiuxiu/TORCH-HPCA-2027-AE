# Noise Analysis — Artifact Evaluation

这个独立目录只复现论文噪声分析图：(a) 是原图的器件噪声示意，(b)–(f) 是五项灵敏度扫描，(g) 是标称跨阻放大器（transimpedance amplifier，TIA）设置下的信噪比（signal-to-noise ratio，SNR）。不依赖原实验目录、Visio、论文 PDF 或远程机器。

[直接查看复现图件 / Browse the reproduced figures](figures/README.md)，无需运行代码。

## 从头复现

在 WSL 或 Linux 的 Bash 中进入本目录。下面用 Python 3.10 创建隔离环境：

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
~~~

如果 Ubuntu 的系统 Python 创建环境时提示缺少 ensurepip，需先安装系统提供的 python3-venv 包，或使用已有 Python 环境。

脚本固定随机种子，重新计算两份 CSV，再与随包提供的论文数据逐行比较。扫描坐标、参数和行顺序必须相同；相对误差和 SNR 允许浮点舍入差异（相对容差 1e-9，绝对容差 1e-12）。通过后再绘图。

- outputs/data/：725 行灵敏度结果，48 行 SNR 结果。
- outputs/figures/：从 b_modulator_magnitude_error 到 g_overall_noise_model 的六张单图，各有 PDF 和 300 dpi PNG。单图的字母在文件名中，合图中才绘制编号。
- outputs/figures/exp_NoiseAnalysis.pdf 和 .png：上方示意图加下方六个子图，PDF 中的示意图和曲线均为矢量。

只想检查画图，不用重新跑实验：

~~~bash
python plot_noise.py --data-dir reference --output-dir outputs/reference_figures
~~~

## 数据与示意图来源

- **(a)** assets/noise_modeling.pdf 从提供的 exp_NoiseAnalysis.pdf 裁出上方矢量示意图，只移去原来的 (a) 编号。合图脚本在原位置重新添加编号。可用 plot_noise.py 的 --schematic 参数指定相同版式的示意图。
- **(b)–(f)** 沿用原实验的 8 个波长、128 个时间步、1024 项点积、1000 次试验和随机种子 20260613。调制器使用均方根相对误差（RMS relative error），横坐标把非负噪声标准差镜像显示；另外四图使用固定误差下的平均相对误差绝对值。WDM 耦合器扫描使用独立的 20260614 随机流。红线是 1/128。
- **(g)** 沿用标称 TIA 电流噪声密度 8 pA/√Hz 和 10 μW 单位光功率。数模转换器（digital-to-analog converter，DAC）扫 1–8 bit，时间累积长度 T 扫 16、32、64、128、256、512。图中绘制总 SNR，CSV 保留输入端和读出端 SNR 便于核对。

绘图优先用系统已安装的 Calibri；没有 Calibri 时使用 Matplotlib 自带的 DejaVu Sans。字体替换不影响数据。包中不含商业字体。
