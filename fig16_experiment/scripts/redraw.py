import runpy
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parents[2] / "thermal_tools"
sys.path.insert(0, str(COMMON))
sys.argv.insert(1, "16")
runpy.run_path(str(COMMON / "plot_fig15_fig16.py"), run_name="__main__")
