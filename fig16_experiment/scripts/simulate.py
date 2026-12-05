import runpy
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "thermal_tools" / "simulation"
sys.path.insert(0, str(ENGINE))
sys.argv.insert(1, "16")
runpy.run_path(str(ENGINE / "replay.py"), run_name="__main__")
