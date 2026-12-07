import argparse
import json
from pathlib import Path

import yaml

from export_workbook import export_workbook, verify_against
from simulate import figure_data, simulate

ROOT = Path(__file__).resolve().parents[2]
MODULE = "power_breakdown"
TEMPLATE = ROOT / "data" / "inputs" / MODULE / "workbook_layout.xlsx"
REFERENCE = ROOT / "data" / "reference" / MODULE / "architecture_breakdown.xlsx"


def main():
    parser = argparse.ArgumentParser(description="Reproduce the TORCH Fig. 11 tile power breakdown.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / f"{MODULE}.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / MODULE)
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--reference", type=Path, default=REFERENCE, help="Workbook containing expected values.")
    verification.add_argument("--no-verify", action="store_true", help="Skip reference verification for modified parameters.")
    parser.add_argument("--table-only", action="store_true", help="Write and verify the workbook without rendering the figure.")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    values = simulate(config)
    data = figure_data(values)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    workbook = args.out_dir / "architecture_breakdown.xlsx"
    export_workbook(TEMPLATE, workbook, values)
    if not args.no_verify:
        verify_against(args.reference, workbook)
    if not args.table_only:
        from plot_fig11 import plot

        plot(data, args.out_dir / "fig11_power_breakdown")
    print(json.dumps(data, indent=2))
    print(f"Total tile power: {sum(data['Overall'].values()):.4f} W")


if __name__ == "__main__":
    main()
