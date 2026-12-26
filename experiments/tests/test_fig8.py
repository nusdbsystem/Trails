"""
Guards Figure 8 and the speed-ups of Section 6.3 against later changes of the code or of the data.

    python experiments/tests/test_fig8.py            (or: python -m pytest <this file>)

The first checks need no data: the keep-best rule of the figure and the rule of the speed-ups.
The others compare with the numbers of the paper kept in experiments/fig8_expected.json:
  - a small experiment on every dataset (2 runs, 8 time budgets) must select models of the expected performance;
    skipped when `base_dir` does not point at exp_data;
  - the result files in out/ must give the drawn points of Figure 8 and the speed-ups;
    skipped for a dataset whose result files are not there.
If one of them fails after a change that was meant to change Figure 8, see experiments/fig8_check.py --update.
"""
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
os.environ.setdefault("log_logger_folder_name", tempfile.mkdtemp(prefix="trails_test_log_"))  # the system logs on import

RESULT_DIR = os.path.join(REPO, "experiments", "out")


def _has_data():
    base = os.environ.get("base_dir")
    return bool(base) and os.path.isdir(os.path.join(base, "benchmark", "scores"))


def test_keep_best_keeps_the_best_model_of_the_smaller_budgets():
    from experiments.fig8 import KEEP_BEST_OF_THE_PAPER, best_so_far, points_of_panel
    # each run on its own; a later budget never shows less than an earlier one
    assert best_so_far([[1.0, 3.0, 2.0, 2.5], [2.0, 1.0, 5.0, 4.0]]) == [[1.0, 3.0, 3.0, 3.0], [2.0, 2.0, 5.0, 5.0]]
    assert KEEP_BEST_OF_THE_PAPER == "both"
    # the rule runs over the drawn budgets only: with 6 of 7 budgets drawn, the one left out is not used
    budgets = [1, 2, 4, 8, 16, 24, 32]
    lines = dict(two_phase=[budgets, [[5, 4, 3, 2, 1, 9, 0]]], training_free=[budgets, [[1, 2, 1, 2, 1, 9, 1]]],
                 training_based=[budgets, [budgets]])
    points = points_of_panel(lines, "cifar10", "both")
    assert points["two_phase"] == [[1, 2, 4, 8, 16, 32], [[5, 5, 5, 5, 5, 5]]]
    assert points["training_free"] == [[1, 2, 4, 8, 16, 32], [[1, 2, 2, 2, 2, 2]]]
    assert points_of_panel(lines, "cifar10", "two_phase")["training_free"][1] == [[1, 2, 1, 2, 1, 1]]
    assert points_of_panel(lines, "cifar10", "none")["two_phase"][1] == [[5, 4, 3, 2, 1, 0]]


def test_first_time_compares_medians_rounded_to_two_decimals():
    from experiments.fig8 import first_time
    minutes = np.array([1.0, 2.0, 3.0, 4.0])
    assert first_time(minutes, np.array([80.20, 80.2749, 80.2751, 80.31]), 80.28) == 3.0   # 80.2751 rounds to 80.28
    assert first_time(minutes, np.array([80.20, 80.29, 80.10, 80.31]), 80.28) == 2.0       # the first time counts
    assert np.isnan(first_time(minutes, np.array([80.0, 80.1, 80.2, 80.27]), 80.28))


def test_speedup_targets_are_those_of_the_paper():
    from experiments.fig8 import TARGETS
    assert TARGETS == {"frappe": 98.00, "uci_diabetes": 67.10, "criteo": 80.30,
                       "cifar10": 94.10, "cifar100": 72.32, "ImageNet16-120": 46.40}


def test_small_experiment_selects_the_expected_models():
    if not _has_data():
        print("   (skipped: base_dir does not point at exp_data)")
        return
    from experiments.fig8_check import DATASETS, check
    found = check(DATASETS, os.environ["base_dir"], RESULT_DIR, ["selections"])
    assert not found, f"{len(found)} selections differ from fig8_expected.json, first: {found[:3]}"


def test_result_files_give_the_figure_and_the_speedups_of_the_paper():
    if not _has_data():
        print("   (skipped: base_dir does not point at exp_data)")
        return
    from experiments.fig8_check import DATASETS, check, has_result_files
    there = [dataset for dataset in DATASETS if has_result_files(dataset, RESULT_DIR)]
    if len(there) < len(DATASETS):
        print(f"   (no result files for {sorted(set(DATASETS) - set(there))}; checked: {there})")
    found = check(there, os.environ["base_dir"], RESULT_DIR, ["figure"])
    assert not found, f"{len(found)} numbers differ from fig8_expected.json, first: {found[:3]}"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
