"""Run the final Monte Carlo experiments, check the data, and redraw the paper figure."""

import argparse
import csv
from math import isclose
from pathlib import Path

import run_noise_experiments
import run_snr_experiments
from plot_noise import DEFAULT_OUTPUT, ROOT, plot


def check_results(actual: Path, expected: Path) -> int:
    """Check all columns against the paper data, allowing floating-point roundoff."""
    with actual.open(encoding="utf-8", newline="") as f:
        actual_header, *actual_rows = csv.reader(f)
    with expected.open(encoding="utf-8", newline="") as f:
        expected_header, *expected_rows = csv.reader(f)
    if actual_header != expected_header or len(actual_rows) != len(expected_rows):
        raise ValueError(f"{actual.name}: CSV columns or row count changed")
    numeric_results = {"relative_error", "snr_in_dB", "snr_ro_dB", "snr_total_dB"}
    for line, (actual_row, expected_row) in enumerate(zip(actual_rows, expected_rows), 2):
        if len(actual_row) != len(actual_header) or len(expected_row) != len(expected_header):
            raise ValueError(f"{actual.name}:{line}: incomplete CSV row")
        for column, value, reference in zip(actual_header, actual_row, expected_row):
            same = (isclose(float(value), float(reference), rel_tol=1e-9, abs_tol=1e-12)
                    if column in numeric_results else value == reference)
            if not same:
                raise ValueError(f"{actual.name}:{line}: {column} = {value}; expected {reference}")
    return len(actual_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output_dir.resolve()

    for experiment in (run_noise_experiments, run_snr_experiments):
        path = experiment.run(output / "data")
        rows = check_results(path, ROOT / "reference" / path.name)
        print(f"Verified {rows} rows: {path.name}", flush=True)
    plot(output / "data", output / "figures")
    print(f"Figures: {output / 'figures'}")


if __name__ == "__main__":
    main()
