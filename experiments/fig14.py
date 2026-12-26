"""
Figure 14: the ratio r = N/K that the coordinator plans with.

    python experiments/reproduce.py fig14 [--dataset cifar10]

The coordinator turns a time budget into a plan: score N models, keep the best K, start SUCCHALF with U epochs
per model (src/coordinator.py). It ties N to K by a fixed ratio r. This experiment gives it one
ratio after the other (kn_rate of the system) and records what the system then selects.

For each run, each time budget (4, 8, 16 and 32 minutes) and each ratio (1, 2, 4, ... 1024): one selection by
the system from the start, made as for Figure 8 (RunModelSelection.select_model_simulate). The coordinator
plans N = r * K, K and U for the budget; the filtering phase scores N models and keeps the best K; SUCCHALF
selects one of the K. Recorded is the performance of the selected model after full training: validation AUC
after 14 epochs on Frappe and 10 on Criteo, test accuracy after 200 epochs on NAS-Bench-201.

Nothing is scored or trained: the scores, the training results and the seconds per scored model and per
training epoch are those of the benchmark, and the search of the filtering phase is read from the stored runs
(<base_dir>/benchmark/filter_traces/, see experiments/fig8.py). Run i uses the stored run i for every budget
and ratio and starts from random.seed(i). The runs are those that are stored: 50 on the tabular datasets, 100
on NAS-Bench-201. About 10 seconds per dataset.

When a budget cannot pay for training two models and scoring 2 * r, the coordinator gives all of it to the
filtering phase and the best-scored model is selected (K = 1). On Criteo this is the case for every ratio at
4 minutes: one epoch for each of two models already takes 250 seconds.

Writes to experiments/out/: fig14_<dataset>.json (every run), fig14_<dataset>.pdf and fig14_legend.pdf. A panel
has one line per time budget: the median over the runs of the performance of the selected model, against N/K.
"""
import sqlite3  # must be loaded before torch in some conda environments
import os
import random
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import plot
from experiments.common import OUT, quiet, write_json

DATASETS = ["frappe", "criteo", "cifar10", "ImageNet16-120"]  # the four panels
BUDGETS_MIN = [4, 8, 16, 32]
RATIOS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
Y_LABEL = {"frappe": "AUC on Frappe", "criteo": "AUC on Criteo", "cifar10": "Test Acc on C10",
           "ImageNet16-120": "Test Acc on IN-16"}
# the image panels leave out the lowest points of the smallest ratios, so that the rest can be told apart
Y_LIMITS = {"frappe": None, "criteo": None, "cifar10": [92.9, 93.9], "ImageNet16-120": [42.5, 45.7]}


def run_dataset(dataset: str, base_dir: str, runs: int = None) -> dict:
    """
    {"budgets_min": [...], "ratios": [...],
     "performance": [budget][run][ratio], in percent,
     "plan": [budget][ratio] = [N, K, U] of the coordinator, ...}
    On NAS-Bench-201 the seconds per scored model are drawn anew for every selection, so N and K differ a
    little from one selection to the next; "plan" is one such draw.
    """
    from experiments.benchmark.filter_runs import make_if_missing
    from src.common.constant import Config
    from src.config import for_dataset
    from src.filtering.runner import stored_filter_runs
    from src.model_selection import RunModelSelection
    from src.benchmark.interface import SimulateTrain

    cfg = for_dataset(dataset, base_dir)
    make_if_missing(dataset, base_dir, cfg.search_space)
    runs = runs or stored_filter_runs(cfg.search_space, dataset).runs
    system = RunModelSelection(cfg.search_space, cfg, is_simulate=True)
    benchmark = SimulateTrain(space_name=cfg.search_space)
    in_percent = 1 if cfg.search_space == Config.NB201 else 100  # NAS-Bench-201 stores percent, the tabular benchmark fractions

    performance = [[] for _ in BUDGETS_MIN]
    random.seed(0)
    plan = []
    for minutes in BUDGETS_MIN:
        plan.append([])
        for ratio in RATIOS:
            cfg.kn_rate = ratio
            K, U, N = system.schedule_only(minutes * 60, [None, None, None])[:3]
            plan[-1].append([N, K, U])

    for run in range(runs):
        random.seed(run)
        for of_budget, minutes in zip(performance, BUDGETS_MIN):
            of_budget.append([])
            for ratio in RATIOS:
                cfg.kn_rate = ratio
                selected = system.select_model_simulate(minutes * 60, run)[0]
                fully_trained = benchmark.get_ground_truth(arch_id=selected, dataset=dataset, epoch_num=None)[0]
                of_budget[-1].append(fully_trained * in_percent)
    return {"dataset": dataset, "runs": runs, "epochs_of_full_training": cfg.refinement.epoch,
            "budgets_min": BUDGETS_MIN, "ratios": RATIOS, "plan": plan, "performance": performance}


def lines_of(result: dict) -> list:
    """One (ratios, median performance in percent) per time budget, in the order of the legend."""
    return [(result["ratios"], np.median(of_budget, axis=0).tolist()) for of_budget in result["performance"]]


def draw(lines: list, dataset: str, out_dir: str) -> str:
    from matplotlib.ticker import FuncFormatter
    fig, ax = plot.plt.subplots(figsize=(6.8, 4.8))
    for (ratios, median), style, minutes in zip(lines, ['-.', '--', '-', ':'], BUDGETS_MIN):
        ax.plot(ratios, median, style, label=r"$T_{max}$=" + f"{minutes} min", linewidth=8)
    ax.set_xscale("log")
    ax.grid()
    ax.set_xlabel("N/K", fontsize=25)
    ax.set_ylabel(Y_LABEL[dataset], fontsize=25)
    if Y_LIMITS[dataset]:
        ax.set_ylim(*Y_LIMITS[dataset])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
    ax.tick_params(axis='both', labelsize=25)
    plot.save_legend(fig, os.path.join(out_dir, "fig14_legend.pdf"), columns=len(BUDGETS_MIN))  # the panels share it
    return plot.save(fig, os.path.join(out_dir, f"fig14_{dataset}.pdf"))


def main(dataset: str, opt) -> None:
    result = quiet(run_dataset, dataset, opt.data, opt.runs)
    write_json(os.path.join(OUT, f"fig14_{dataset}.json"), result)
    lines = lines_of(result)
    print(f"\n## Fig 14 {dataset}: {result['runs']} runs, median performance (%) of the selected model, as 'N/K: median'")
    for minutes, (ratios, median) in zip(BUDGETS_MIN, lines):
        print(f"  line {minutes:2d} min: " + "  ".join(f"{ratio:g}: {value:.2f}" for ratio, value in zip(ratios, median)))
    plot.draw(draw, lines, dataset, OUT)
