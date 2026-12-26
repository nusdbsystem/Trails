"""
Guards Figure 8 and the speed-ups of Section 6.3: checks that the code, the benchmark data and the result files
still give the numbers of the paper, which are kept in experiments/fig8_expected.json.

    python experiments/fig8_check.py --base_dir ../exp_data

Two checks for each of the six datasets:
  selections  A small experiment made now (2 runs, 8 time budgets, a few seconds in all, nothing is trained):
              the performance of every model selected by 2Phase-MS and by Training-Free MS must be the expected
              one. A change of the coordinator, of the filtering phase, of SUCCHALF, of the times the planning
              uses or of the benchmark data shows here, without the full experiment.
  figure      From the result files in --result_dir: the points drawn in Figure 8 (the median of each line, with
              the keep-best rule of the figure), the red line, and the speed-up with its two times.
              Skipped for a dataset whose result files are not there.

It prints every number that differs and ends with exit code 1 if any does.

--update writes what the code gives now to fig8_expected.json. Only for a change that is meant to change
Figure 8: the figure and the numbers quoted in the paper and in reproduce.md are then to be updated too.
"""
import sqlite3  # must be loaded before torch in some conda environments
import argparse
import contextlib
import io
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import fig8
from experiments.common import OUT, read_json, write_json
from experiments.fig8 import DATASETS, TARGETS, has_result_files

EXPECTED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig8_expected.json")
SMALL_RUNS = 2
SMALL_BUDGETS = 8
CHECKS = ["selections", "figure"]


def selections_now(dataset: str, base_dir: str) -> dict:
    """The small experiment: SMALL_RUNS runs at SMALL_BUDGETS budgets spread over the budgets of the figure."""
    budgets = fig8.budgets_of(dataset)
    kept = sorted({int(round(i)) for i in np.linspace(0, len(budgets) - 1, SMALL_BUDGETS)})
    with contextlib.redirect_stdout(io.StringIO()):
        result = fig8.run_two_phase(dataset, base_dir, runs=SMALL_RUNS, workers=1, budgets=[budgets[i] for i in kept])
    return {key: result[key] for key in ("budgets_min", "two_phase", "training_free")}


def figure_now(dataset: str, result_dir: str) -> dict:
    """The drawn points of the dataset's panel (performance in percent, time in minutes) and its speed-up."""
    lines = fig8.lines_of_result(result_dir, dataset)
    out = {name: {"minutes": minutes, "median": np.median(np.array(runs, dtype=float), axis=0).tolist()}
           for name, (minutes, runs) in fig8.points_of_panel(lines, dataset).items()}
    out["best_of_benchmark"] = lines["best"]
    out["speedup"] = fig8.speedup(result_dir, dataset, TARGETS[dataset])
    return out


def differences(expected, got, where: str = "") -> list:
    """Every place where `got` is not `expected`; numbers may differ by rounding only."""
    if isinstance(expected, dict) and isinstance(got, dict):
        out = [f"{where}/{key}: missing" for key in expected if key not in got]
        for key in expected:
            if key in got:
                out += differences(expected[key], got[key], f"{where}/{key}")
        return out
    if isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return [f"{where}: {len(expected)} values expected, {len(got)} found"]
        return [d for i, (e, g) in enumerate(zip(expected, got)) for d in differences(e, g, f"{where}[{i}]")]
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return [] if abs(expected - got) <= 1e-6 + 1e-9 * abs(expected) else [f"{where}: expected {expected}, found {got}"]
    return [] if expected == got else [f"{where}: expected {expected!r}, found {got!r}"]


def numbers_now(datasets: list, base_dir: str, result_dir: str, checks: list = CHECKS) -> dict:
    out = {}
    for dataset in datasets:
        out[dataset] = {}
        if "selections" in checks:
            out[dataset]["selections"] = selections_now(dataset, base_dir)
        if "figure" in checks and has_result_files(dataset, result_dir):
            out[dataset]["figure"] = figure_now(dataset, result_dir)
    return out


def read_expected() -> dict:
    return read_json(EXPECTED_FILE)


def check(datasets: list, base_dir: str, result_dir: str, checks: list = CHECKS) -> list:
    """:return: the differences from fig8_expected.json, an empty list when everything is as expected."""
    expected, now = read_expected(), numbers_now(datasets, base_dir, result_dir, checks)
    found = []
    for dataset in datasets:
        for name, numbers in now[dataset].items():
            found += differences(expected[dataset][name], numbers, f"{dataset}/{name}")
    return found


def print_figure(dataset: str, figure: dict) -> None:
    unit = "validation AUC" if fig8.in_percent(dataset) == 100 else "test accuracy"
    print(f"\n{dataset}: median {unit} (%) at the drawn points; red line {figure['best_of_benchmark']:.3f}")
    for name, label in (("two_phase", "2Phase-MS"), ("training_free", "Training-Free MS"),
                        ("training_based", "Training-Based MS")):
        points = ", ".join(f"{m:.3g} min {v:.3f}" for m, v in zip(figure[name]["minutes"], figure[name]["median"]))
        print(f"    {label:18s} {points}")
    s = figure["speedup"]
    print(f"    speed-up at {s['target']:.2f}: Training-Based MS {s['training_based_min']:.1f} min / 2Phase-MS "
          f"{s['two_phase_min']:.2f} min = {s['speedup']:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="*", default=DATASETS, choices=DATASETS)
    parser.add_argument("--base_dir", default="../exp_data/", help="folder with the benchmark data")
    parser.add_argument("--result_dir", default=OUT)
    parser.add_argument("--check", nargs="*", default=CHECKS, choices=CHECKS)
    parser.add_argument("--update", action="store_true", help="write the current numbers to fig8_expected.json")
    cli = parser.parse_args()

    os.environ.setdefault("base_dir", cli.base_dir)
    os.environ.setdefault("log_logger_folder_name", os.path.join(OUT, "logs"))
    os.environ.setdefault("log_file_name", "fig8_check.log")

    current = numbers_now(cli.dataset, cli.base_dir, cli.result_dir, cli.check)
    for name in cli.dataset:
        if "figure" in current[name]:
            print_figure(name, current[name]["figure"])
        elif "figure" in cli.check:
            print(f"\n{name}: no result files in {cli.result_dir}, the figure is not checked")

    if cli.update:
        stored = read_expected() if os.path.exists(EXPECTED_FILE) else {}
        for name in cli.dataset:
            stored.setdefault(name, {}).update(current[name])
        write_json(EXPECTED_FILE, stored, indent=1)
        print(f"\nwritten: {EXPECTED_FILE}")
        sys.exit(0)

    wanted = read_expected()
    problems = [d for name in cli.dataset for part, numbers in current[name].items()
                for d in differences(wanted[name][part], numbers, f"{name}/{part}")]
    print()
    for problem in problems[:60]:
        print("DIFFERENT", problem)
    checked = ", ".join(f"{name} ({' and '.join(current[name]) or 'nothing'})" for name in cli.dataset)
    print(f"{len(problems)} difference(s) from {os.path.basename(EXPECTED_FILE)}; checked: {checked}")
    sys.exit(1 if problems else 0)
