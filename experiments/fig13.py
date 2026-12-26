"""
Figure 13: the three budget-aware algorithms of the refinement phase, UNIFORM, SUCCREJCT and SUCCHALF.

    python experiments/reproduce.py fig13 [--dataset cifar10]

100 runs; each run draws 400 models at random. For every time budget, each algorithm
    1. turns the budget into U, the epochs it trains a model for in its first round: the largest U whose whole
       schedule for 400 models fits into the budget;
    2. runs its schedule on the 400 models and keeps one of them.
Recorded is the performance of the kept model after full training: test accuracy after 200 epochs on
NAS-Bench-201, validation AUC after 14 epochs on Frappe. When the budget cannot pay for the schedule with
U = 1, the algorithm cannot run and null is recorded.

Nothing is trained: accuracies are looked up in the benchmark (a few seconds per dataset). An epoch is charged
with a fixed number of seconds: on Frappe the time per epoch on a GPU that Figure 9(a) uses, on NAS-Bench-201
the median time of the first epoch over all models, because the 400 models are drawn at random.

The budgets are the 12 of the published figure (10 seconds to 50,000 minutes, 10,000 on Frappe, evenly spaced
on a log scale) and the 11 points halfway between them.

Writes to experiments/out/: fig13_<dataset>.json (every run) and fig13_<dataset>.pdf: for each algorithm, the
median of the runs and the band from the 25% to the 75% quantile, at the budgets with which it can run.
"""
import os
import random
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import plot
from experiments.common import OUT, quiet, write_json

DATASETS = ["frappe", "cifar10", "cifar100", "ImageNet16-120"]  # the four panels
ALGORITHMS = ["UNIFORM", "SUCCREJCT", "SUCCHALF"]  # in the order of the legend
MODELS = 400
RUNS = 100
ETA = 3
SEED = 0
MAX_MINUTES = {"frappe": 10000}  # largest budget; 50,000 minutes on the other datasets
Y_LABEL = {"frappe": "AUC on Frappe", "cifar10": "Test Acc on C10", "cifar100": "Test Acc on C100",
           "ImageNet16-120": "Test Acc on IN-16"}
Y_LIMITS = {"frappe": [97.86, 98.06], "cifar10": [93.2, 94.15], "cifar100": [67.0, 73.0], "ImageNet16-120": [43.4, 46.6]}


def budgets_in_minutes(dataset: str) -> list:
    return (np.logspace(np.log10(10), np.log10(MAX_MINUTES.get(dataset, 50000) * 60), num=23) / 60).tolist()


def seconds_per_epoch(dataset: str, search_space: str) -> float:
    from src.common.constant import Config
    if search_space == Config.NB201:
        from src.benchmark.store import TrainedTable
        return float(np.median(TrainedTable.load(Config.NB201, dataset)["time"][:, 0]))
    from src.benchmark.tabular import GTMLP
    return GTMLP(dataset).get_train_one_epoch_time("gpu")


def run_dataset(dataset: str, base_dir: str, runs: int = RUNS) -> dict:
    """{"budgets_min": [...], "performance": {algorithm: [run][budget] percent or None}, ...}"""
    from src.common.constant import Config
    from src.config import for_dataset
    from src.refinement.succhalf import SuccessiveHalving
    from src.refinement.succreject import SuccessiveRejects
    from src.refinement.uniform import UniformAllocation
    from src.benchmark.interface import SimulateTrain
    from src.search_space.init_search_space import init_search_space

    cfg = for_dataset(dataset, base_dir)
    cfg.device = "gpu"
    space, benchmark = init_search_space(cfg), SimulateTrain(space_name=cfg.search_space)
    epoch_seconds = seconds_per_epoch(dataset, cfg.search_space)
    controllers = {"UNIFORM": UniformAllocation, "SUCCREJCT": SuccessiveRejects, "SUCCHALF": SuccessiveHalving}
    algorithms = {name: controllers[name](search_space_ins=space, dataset_name=dataset, eta=ETA,
                                          time_per_epoch=epoch_seconds, cfg=cfg) for name in ALGORITHMS}
    budgets = budgets_in_minutes(dataset)
    in_percent = 1 if cfg.search_space == Config.NB201 else 100  # NAS-Bench-201 stores percent, the tabular benchmark fractions

    # the epochs of the first round for every budget; None when the budget is too small
    first_round = {name: [] for name in ALGORITHMS}
    for name, algorithm in algorithms.items():
        for minutes in budgets:
            try:
                first_round[name].append(min(cfg.refinement.epoch, algorithm.schedule_budget_per_model_based_on_T(
                    cfg.search_space, minutes * 60, MODELS)))
            except ValueError:
                first_round[name].append(None)

    rng = random.Random(SEED)
    model_ids = benchmark.query_all_model_ids(dataset)
    performance = {name: [] for name in ALGORITHMS}
    epochs_used = {}  # of each schedule; the same in every run
    for _ in range(runs):
        models = rng.sample(model_ids, MODELS)
        for name, algorithm in algorithms.items():
            of_first_round = {None: (None, None)}  # the same first round gives the same result, whatever the budget
            for epochs in first_round[name]:
                if epochs not in of_first_round:
                    kept, _, used, _ = algorithm.run_refinement(epochs, models)
                    fully_trained = benchmark.get_ground_truth(arch_id=kept, dataset=dataset, epoch_num=cfg.refinement.epoch)[0]
                    of_first_round[epochs] = (fully_trained * in_percent, used)
            performance[name].append([of_first_round[epochs][0] for epochs in first_round[name]])
            epochs_used[name] = [of_first_round[epochs][1] for epochs in first_round[name]]
    return {"dataset": dataset, "runs": runs, "models": MODELS, "epoch_seconds": epoch_seconds,
            "budgets_min": budgets, "first_round_epochs": first_round, "epochs_used": epochs_used,
            "performance": performance}


def lines_of(result: dict) -> dict:
    """{algorithm: (budgets, 25% quantile, median, 75% quantile)} at the budgets with which every run could be made"""
    out = {}
    for name in ALGORITHMS:
        runs = np.array(result["performance"][name], dtype=float)  # None becomes nan
        can_run = ~np.isnan(runs).any(axis=0)
        low, median, high = np.quantile(runs[:, can_run], [.25, .5, .75], axis=0)
        out[name] = (np.array(result["budgets_min"])[can_run], low, median, high)
    return out


def show(result: dict) -> None:
    lines = lines_of(result)
    print(f"{'Tmax (min)':>11s}" + "".join(f"{name:>12s}" for name in ALGORITHMS))
    for budget in result["budgets_min"]:
        row = [lines[name][2][list(lines[name][0]).index(budget)] if budget in lines[name][0] else None for name in ALGORITHMS]
        if any(value is not None for value in row):
            print(f"{budget:11.1f}" + "".join(f"{'-' if value is None else f'{value:.3f}':>12s}" for value in row))


def draw(result: dict, dataset: str, out_dir: str) -> str:
    from matplotlib.ticker import MaxNLocator
    fig, ax = plot.plt.subplots(figsize=(6.8, 4.8))
    for (name, (budgets, low, median, high)), style in zip(lines_of(result).items(), ['-.', '--', '-']):
        ax.plot(budgets, median, style, label=name, linewidth=8)
        ax.fill_between(budgets, low, high, alpha=0.2)
    ax.set_xscale("log")
    ax.grid()
    ax.set_xlabel(r"Response Time Threshold $T_{max}$ (min)", fontsize=20)
    ax.set_ylabel(Y_LABEL[dataset], fontsize=20)
    ax.set_ylim(*Y_LIMITS[dataset])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=False))
    ax.tick_params(axis='both', labelsize=20)
    fig.tight_layout()
    return plot.save(fig, os.path.join(out_dir, f"fig13_{dataset}.pdf"))


def main(dataset: str, opt) -> None:
    result = quiet(run_dataset, dataset, opt.data, opt.runs or RUNS)
    write_json(os.path.join(OUT, f"fig13_{dataset}.json"), result)
    print(f"\n## Fig 13 {dataset}: {result['models']} models, {result['runs']} runs, one epoch = "
          f"{result['epoch_seconds']:.1f} s, median performance (%); '-' = the budget is too small for the algorithm")
    show(result)
    plot.draw(draw, result, dataset, OUT)
