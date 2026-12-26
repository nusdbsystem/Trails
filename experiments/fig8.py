"""
Figure 8: model selection under a time budget on six datasets, and the speed-ups of Section 6.3.

    python experiments/reproduce.py fig8 [--dataset criteo] [--jobs 16]
    python experiments/reproduce.py speedup [--scan]

The three lines of a panel
  2Phase-MS          for each time budget T, a selection by the system from the start: the coordinator plans
                     N, K, U for T; the filtering phase scores N models and keeps the best K; SUCCHALF selects
                     one of the K.
  Training-Free MS   the whole budget goes to the filtering phase and its best model is selected.
  Training-Based MS  regularized evolution in which every model that comes up is trained for the epochs of the
                     paper; after each model, the minutes used so far and the best performance found so far.
Reported is the performance of the selected model after full training: validation AUC after 14 epochs on
Frappe, 1 on Diabetes and 10 on Criteo, test accuracy after 200 epochs on NAS-Bench-201.

Nothing is built, scored or trained here (RunModelSelection.select_model_simulate): the scores, the training
results and the seconds per scored model and per training epoch are those of the benchmark. The search of the
filtering phase is made once per run and kept in <base_dir>/benchmark/filter_traces/
(experiments/benchmark/filter_runs.py; made first if the file is missing), and a budget reads its first N steps.
Run r uses the stored run r and starts from random.seed(r); the result does not depend on --jobs.

Seconds of training a model for Training-Based MS: NAS-Bench-201 stores them for every model. The times stored
in the tabular benchmark were measured on a shared server under load, so there every model takes epochs * t2
seconds, with t2 the seconds per epoch that the coordinator plans with on the same dataset
(GTMLP.get_train_one_epoch_time("gpu")): the baseline and 2Phase-MS are timed with the same clock.

Writes to experiments/out/: fig8_<dataset>.json (2Phase-MS and Training-Free MS: every run at every budget),
fig8_<dataset>_training_based.json, fig8_<dataset>.pdf, fig8_legend.pdf and fig8_<dataset>_speedup.json.

The figure. Each line is the median over the runs with the band between the 25% and the 75% quantile, at a few
of the times: those closest to positions spaced evenly on the log scale (POINTS). The points of 2Phase-MS and
of Training-Free MS keep the best model over growing budgets (best_so_far). The red line is the best
performance of the benchmark. ENAS, DARTS, TE-NAS and KNAS on the image panels are the numbers of other papers
(OTHER_PAPERS); the KNAS point of a tabular panel is the result of experiments/benchmark/knas.py at the time
of the paper.

The speed-up = first time at which Training-Based MS has reached a target performance
               / smallest time budget with which 2Phase-MS reaches it.
  - The median over the runs, in percent, is compared with the target after rounding to two decimals, the
    precision of the paper.
  - 2Phase-MS: the median of the model selected with each time budget, exactly as the result file has it. The
    keep-best rule of the figure is not applied, which can only make the speed-up smaller.
  - Training-Based MS: at each moment, the median over the runs of the best model trained so far.
A speed-up depends on its target; --scan prints it at every level the median of 2Phase-MS reaches. On Criteo,
2Phase-MS is at 80.29 with a budget of 22 seconds (filtering phase only) and takes its next step, to 80.32,
with 201 minutes: the speed-up is several hundred below 80.30 and 2.7x at 80.30.
"""
import sqlite3  # must be loaded before torch in some conda environments
import argparse
import contextlib
import io
import multiprocessing
import os
import random
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import plot
from experiments.common import OUT, quiet, read_json, write_json
from src import config
from src.config import IMAGE_DATASETS, TABULAR_DATASETS, for_dataset

DATASETS = ["frappe", "uci_diabetes", "criteo", "cifar10", "cifar100", "ImageNet16-120"]
# target performance (%) of the speed-ups: Section 6.4 states those of the tabular datasets (Figure 9(b) uses
# the same), Section 6.3 those of NAS-Bench-201
TARGETS = {"frappe": 98.00, "uci_diabetes": 67.10, "criteo": 80.30,
           "cifar10": 94.10, "cifar100": 72.32, "ImageNet16-120": 46.40}

# ---------------------------------------------------------------- 2Phase-MS and Training-Free MS
# runs: the stored runs of the filtering phase hold 50 runs for the tabular datasets and 100 for the image ones
RUNS = {**dict.fromkeys(TABULAR_DATASETS, 50), **dict.fromkeys(IMAGE_DATASETS, 100)}
# time budgets in minutes. Image: 1 and 5 seconds, then a grid up to the largest budget of the panel
BUDGETS_MIN = {
    "cifar10": [0.017, 0.083] + list(range(1, 350, 4)),
    "cifar100": [0.017, 0.083] + list(range(1, 650, 4)),
    "ImageNet16-120": [0.017, 0.083] + list(range(1, 1994, 8)),
}
# tabular: NUM_BUDGETS budgets spaced evenly on a log scale from 1 second to the largest budget of the panel
MAX_BUDGET_MIN = {"frappe": 1500, "uci_diabetes": 20, "criteo": 1000}
NUM_BUDGETS = 97

_SHARED = {}  # what the worker processes inherit


def budgets_of(dataset: str) -> list:
    """Every time budget (minutes) of the dataset's panel."""
    if dataset in BUDGETS_MIN:
        return list(BUDGETS_MIN[dataset])
    from src.utils.log_scale import log_scale_x_array
    return [float(ele) for ele in log_scale_x_array(num_points=NUM_BUDGETS, max_minute=MAX_BUDGET_MIN[dataset])]


def selections_of_run(run: int) -> dict:
    runner, truth, dataset, budgets = _SHARED["runner"], _SHARED["truth"], _SHARED["dataset"], _SHARED["budgets"]
    random.seed(run)
    out = {"two_phase": [], "two_phase_seconds": [], "training_free": []}
    with contextlib.redirect_stdout(io.StringIO()):
        for minutes in budgets:
            model, _, _, _, seconds = runner.select_model_simulate(minutes * 60, run, only_filtering=False)
            out["two_phase"].append(truth.get_ground_truth(arch_id=model, dataset=dataset, epoch_num=None)[0])
            out["two_phase_seconds"].append(seconds)
        for minutes in budgets:
            model = runner.select_model_simulate(minutes * 60, run, only_filtering=True)[0]
            out["training_free"].append(truth.get_ground_truth(arch_id=model, dataset=dataset, epoch_num=None)[0])
    return out


def run_two_phase(dataset: str, base_dir: str, runs: int = None, workers: int = 1, budgets: list = None) -> dict:
    """
    :return: {"budgets_min": [budget], "two_phase": [run][budget], "training_free": [run][budget], ...};
             "two_phase_seconds" is the time of each 2Phase-MS selection when every training takes the seconds
             the benchmark stores for that model: what the budget is to be compared with.
    On NAS-Bench-201 every selection draws the seconds per scored model from the measured range, one draw after
    the other, so the result of a budget belongs to its list of budgets; the tabular datasets use fixed times.
    """
    from experiments.benchmark.filter_runs import make_if_missing
    from src.filtering.runner import stored_filter_runs
    from src.model_selection import RunModelSelection
    from src.benchmark.interface import SimulateTrain

    cfg = for_dataset(dataset, base_dir)
    runs, budgets = runs or RUNS[dataset], list(budgets or budgets_of(dataset))
    make_if_missing(dataset, base_dir, cfg.search_space, workers)
    runner = RunModelSelection(cfg.search_space, cfg, is_simulate=True)
    # read the stored runs and the table of training results before the workers start
    stored = stored_filter_runs(cfg.search_space, dataset)
    if runs > stored.runs:
        raise ValueError(f"{runs} runs asked, {stored.runs} runs of the filtering phase are stored for {dataset}")
    truth = SimulateTrain(space_name=cfg.search_space)
    truth.get_ground_truth(arch_id=str(stored.model_id[0, 0]), dataset=dataset)
    _SHARED.update(runner=runner, truth=truth, dataset=dataset, budgets=budgets)

    if workers <= 1:
        results = [selections_of_run(run) for run in range(runs)]
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = pool.map(selections_of_run, range(runs), chunksize=1)

    return {
        "dataset": dataset,
        "search_space": cfg.search_space,
        "runs": runs,
        "epochs_of_full_training": cfg.refinement.epoch,
        "budgets_min": budgets,
        "two_phase": [r["two_phase"] for r in results],
        "two_phase_seconds": [r["two_phase_seconds"] for r in results],
        "training_free": [r["training_free"] for r in results],
    }


# ---------------------------------------------------------------- Training-Based MS
# runs and models trained in a run, as at the time of the paper
TRAINING_BASED_RUNS = {"frappe": 50, "uci_diabetes": 50, "criteo": 100,
                       "cifar10": 50, "cifar100": 50, "ImageNet16-120": 50}
TRAINING_BASED_MODELS = {"frappe": 19000, "uci_diabetes": 9000, "criteo": 5000,
                         "cifar10": 1000, "cifar100": 1000, "ImageNet16-120": 1000}


def training_based_run(run: int):
    """One run: minutes used and best performance found, after each model trained."""
    from src.filtering.search.controller import SampleController
    from src.filtering.search.regularized_ea import RegularizedEASampler
    from src.refinement.evaluator import RefinementEvaluator

    cfg, space, models = _SHARED["cfg"], _SHARED["space"], _SHARED["models"]
    random.seed(run)
    sampler = SampleController(RegularizedEASampler(
        space, population_size=cfg.filtering.population_size, sample_size=cfg.filtering.sample_size))
    evaluator = RefinementEvaluator(space, cfg.dataset, is_simulate=True, train_loader=None, val_loader=None, cfg=cfg)

    seconds_of_tabular_model = _SHARED["seconds_of_tabular_model"]
    minutes, best_so_far = [], []
    seconds_used, best = 0.0, float("-inf")
    while len(minutes) < models:
        arch_id, _ = sampler.sample_next_arch()
        try:
            performance, seconds = evaluator.evaluate(str(arch_id), cfg.refinement.epoch)
        except KeyError:
            continue  # the benchmark has no training result for this model
        if seconds_of_tabular_model is not None:
            seconds = seconds_of_tabular_model
        sampler.fit_sampler(str(arch_id), {"AUC": performance})
        seconds_used += seconds
        best = max(best, performance)
        minutes.append(seconds_used / 60)
        best_so_far.append(best)
    return minutes, best_so_far


def run_training_based(dataset: str, base_dir: str, workers: int = 1) -> dict:
    """:return: {"sys_time_budget": [run][model] minutes, "sys_acc": [run][model] best performance so far, ...}"""
    from src.common.constant import Config
    from src.benchmark.interface import SimulateTrain
    from src.benchmark.tabular import GTMLP
    from src.search_space.init_search_space import init_search_space

    cfg = for_dataset(dataset, base_dir)
    space = init_search_space(cfg)
    if hasattr(space, "load"):
        space.load()
    # read the table before the workers start
    SimulateTrain(space_name=cfg.search_space).query_all_model_ids(dataset)
    runs, models = TRAINING_BASED_RUNS[dataset], TRAINING_BASED_MODELS[dataset]
    seconds_of_tabular_model = None
    if cfg.search_space == Config.MLPSP:
        seconds_of_tabular_model = cfg.refinement.epoch * GTMLP(dataset).get_train_one_epoch_time("gpu")
    _SHARED.update(cfg=cfg, space=space, models=models, seconds_of_tabular_model=seconds_of_tabular_model)

    if workers <= 1:
        results = [training_based_run(run) for run in range(runs)]
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = pool.map(training_based_run, range(runs), chunksize=1)
    return {"dataset": dataset, "epochs": cfg.refinement.epoch, "runs": runs, "models_trained_per_run": models,
            "seconds_of_tabular_model": seconds_of_tabular_model,
            "sys_time_budget": [r[0] for r in results], "sys_acc": [r[1] for r in results]}


# ---------------------------------------------------------------- the result files
def result_file(result_dir: str, dataset: str) -> str:
    return os.path.join(result_dir, f"fig8_{dataset}.json")


def training_based_file(result_dir: str, dataset: str) -> str:
    return os.path.join(result_dir, f"fig8_{dataset}_training_based.json")


def has_result_files(dataset: str, result_dir: str) -> bool:
    return os.path.exists(result_file(result_dir, dataset)) and os.path.exists(training_based_file(result_dir, dataset))


def in_percent(dataset: str) -> int:
    """NAS-Bench-201 stores percent, the tabular benchmark fractions."""
    return 100 if dataset in TABULAR_DATASETS else 1


# ---------------------------------------------------------------- the speed-ups
def two_phase_median(result_dir: str, dataset: str) -> (np.ndarray, np.ndarray):
    """Time budgets in minutes, and the median over the runs of the performance (%) of the selected model."""
    result = read_json(result_file(result_dir, dataset))
    return (np.array(result["budgets_min"], dtype=float),
            np.median(np.array(result["two_phase"]) * in_percent(dataset), axis=0))


def training_based_median(result_dir: str, dataset: str) -> (np.ndarray, np.ndarray):
    """Every moment (minutes) at which a run finishes a training, and the median over the runs of the best
    performance (%) found by then; a run that has not finished its first training counts as 0."""
    baseline = read_json(training_based_file(result_dir, dataset))
    times = [np.array(run, dtype=float) for run in baseline["sys_time_budget"]]
    best = [np.maximum.accumulate(np.array(run, dtype=float)) * in_percent(dataset) for run in baseline["sys_acc"]]
    moments = np.unique(np.concatenate(times))
    by_run = []
    for t, b in zip(times, best):
        done = np.searchsorted(t, moments, side="right")  # trainings finished at each moment
        by_run.append(np.where(done > 0, b[np.maximum(done - 1, 0)], 0.0))
    return moments, np.median(np.array(by_run), axis=0)


def first_time(minutes: np.ndarray, median: np.ndarray, target: float) -> float:
    """The first of `minutes` at which the median, rounded to two decimals, is at least the target; NaN if never."""
    reached = np.round(median, 2) >= target - 1e-9
    return float(minutes[np.argmax(reached)]) if reached.any() else float("nan")


def speedup(result_dir: str, dataset: str, target: float) -> dict:
    ours = first_time(*two_phase_median(result_dir, dataset), target)
    theirs = first_time(*training_based_median(result_dir, dataset), target)
    return {"target": target, "two_phase_min": ours, "training_based_min": theirs, "speedup": theirs / ours}


def levels(result_dir: str, dataset: str, most: int = 8) -> list:
    """The highest performance levels (two decimals) that the median of 2Phase-MS reaches."""
    _, median = two_phase_median(result_dir, dataset)
    return sorted({float(v) for v in np.round(median, 2)})[-most:]


# ---------------------------------------------------------------- the figure
# the lines in the order they are drawn, with their names in the legend
LINES = [("training_based", "Training-Based MS"), ("training_free", "Training-Free MS"), ("two_phase", "2Phase-MS")]
# drawn points of 2Phase-MS, of Training-Free MS and of Training-Based MS
POINTS = {**dict.fromkeys(TABULAR_DATASETS, (7, 12, 7)), **dict.fromkeys(IMAGE_DATASETS, (6, 6, 6))}
# tabular panels: name on the y-axis; range of the axes; size of the figure; KNAS: AUC (%) and seconds
TABULAR_PANELS = {
    "frappe": dict(y_name="FRAPPE", x_lim=[0.01, 11000], y_lim=[97.85, 98.18], figure_size=(6.8, 4.8),
                   knas=[97.94285967933458, 22.349602699279785 + 210]),
    "uci_diabetes": dict(y_name="DIABETES", x_lim=[0.01, 100], y_lim=[61.811, 68.1], figure_size=(6.8, 5),
                         knas=[65.43367453301122, 41.58024]),
    "criteo": dict(y_name="CRITEO", x_lim=[0.01, 5000], y_lim=[80.121, 80.349], figure_size=(6.8, 4.8),
                   knas=[80.20160802454794, 6277.039093732834]),
}
# image panels: name on the y-axis; y-range of the upper part; y-range of the lower part (weight-sharing
# methods); accuracies below `split` are drawn in the lower part
IMAGE_PANELS = {
    "cifar10": dict(y_name="C10", upper=[91, 94.5], lower=[53.5, 55], split=60),
    "cifar100": dict(y_name="C100", upper=[64, 74], lower=[14.5, 16], split=20),
    "ImageNet16-120": dict(y_name="IN16", upper=[33, 48.5], lower=[15.5, 17], split=34),
}
# [name, test accuracy (%), seconds], from http://proceedings.mlr.press/v139/xu21m/xu21m.pdf
OTHER_PAPERS = {
    "cifar10": [["ENAS (Weight sharing)", 54.30, 13314.51], ["DARTS-V1 (Weight sharing)", 54.30, 16281],
                ["DARTS-V2", 54.30, 43277], ["TE-NAS (Training-Free)", 93.90, 2200],
                ["KNAS (Training-Free)", 93.38, 4400]],
    "cifar100": [["ENAS (Weight sharing)", 15.61, 13314.51], ["DARTS-V1 (Weight sharing)", 15.61, 16281],
                 ["DARTS-V2", 15.61, 43277], ["TE-NAS (Training-Free)", 71.24, 4600],
                 ["KNAS (Training-Free)", 70.78, 9200]],
    "ImageNet16-120": [["ENAS (Weight sharing)", 16.32, 13314.51], ["DARTS-V1 (Weight sharing)", 16.32, 16281],
                       ["DARTS-V2", 16.32, 43277], ["TE-NAS (Training-Free)", 42.38, 10000],
                       ["KNAS (Training-Free)", 44.63, 20000]],
}
LEGEND = ['TE-NAS (Training-Free)', 'KNAS (Training-Free)', 'ENAS (Weight sharing)', 'DARTS-V1 (Weight sharing)',
          'DARTS-V2', 'Training-Based MS', 'Training-Free MS', '2Phase-MS', 'Global Best Acc/AUC']
KEEP_BEST = ["none", "two_phase", "both"]
KEEP_BEST_OF_THE_PAPER = "both"  # what Figure 8 shows


def lines_of_result(result_dir: str, dataset: str) -> dict:
    """The lines of one panel from the result files: {line: [minutes, performance (%) of every run at them]},
    and "best", the best performance (%) of the benchmark after the epochs of the paper."""
    from src.benchmark.store import TrainedTable

    facts = config.DATASETS[dataset]
    result, baseline = read_json(result_file(result_dir, dataset)), read_json(training_based_file(result_dir, dataset))
    table, scale = TrainedTable.load(facts.search_space, dataset), in_percent(dataset)
    if dataset in TABULAR_DATASETS:
        best = table["valid_auc"][:, facts.epochs - 1].max()
    else:
        best = table["test_accuracy"][:, -1].max()
    percent = lambda runs: (np.array(runs) * scale).tolist()
    return {"two_phase": [result["budgets_min"], percent(result["two_phase"])],
            "training_free": [result["budgets_min"], percent(result["training_free"])],
            "training_based": [np.median(np.array(baseline["sys_time_budget"]), axis=0).tolist(),
                               percent(baseline["sys_acc"])],
            "best": float(best) * scale}


def best_so_far(runs: list) -> list:
    """
    The keep-best rule. `runs` is [run][drawn budget], budgets from small to large: the performance after full
    training of the model selected with each budget.

    The budgets of the figure are tried from small to large, and the model selected with each of them is
    trained fully for the report. With the rule, a larger budget does not give up a better model that a
    smaller budget has already found: the point at budget T is the best of the models selected, in the same
    run, with T and with the smaller budgets drawn in the figure. "Best" is by the performance after full
    training, the value on the y-axis. Without the rule a curve can go down when the budget grows, since
    a larger budget is a new selection that scores other models and does not always end with a better one.

    What the x-axis counts stays the same: the time budget of the selection made with T. It does not count
    the selections made with the smaller budgets, and, as for every line of the figure built from selections,
    it does not count the full training of a selected model.
    """
    return np.maximum.accumulate(np.array(runs, dtype=float), axis=1).tolist()


def thin(minutes: list, points: int) -> list:
    """Positions in `minutes` of the values closest to `points` positions spaced evenly on the log scale."""
    from src.utils.log_scale import sample_in_log_scale_new
    return [int(i) for i in sample_in_log_scale_new(minutes, points)]


def points_of_panel(lines: dict, dataset: str, keep_best: str = KEEP_BEST_OF_THE_PAPER) -> dict:
    """
    What is drawn of one panel: {line: [the kept times in minutes, the performance (%) of every run at them]}.
    keep_best: "both" (the figure of the paper): 2Phase-MS and Training-Free MS keep the best model so far;
    "two_phase": only 2Phase-MS does; "none": every point is the model selected with that budget.
    Training-Based MS always shows the best model trained so far; its time includes every training.
    """
    out = {}
    for (name, _), points in zip(reversed(LINES), POINTS[dataset]):
        minutes, runs = lines[name]
        positions = thin(minutes, points)
        if name == "training_based" and dataset in TABULAR_DATASETS:
            positions = positions[:-1]  # the end of the search is not drawn
        positions = sorted(set(positions))
        out[name] = [[minutes[i] for i in positions], np.array(runs)[:, positions].tolist()]
    if keep_best in ("two_phase", "both"):
        out["two_phase"][1] = best_so_far(out["two_phase"][1])
    if keep_best == "both":
        out["training_free"][1] = best_so_far(out["training_free"][1])
    return out


def draw_lines(axes: list, points: dict) -> None:
    """The three lines on the first of `axes`, and their bands on all of them."""
    for i, (name, label) in enumerate(LINES):
        minutes, runs = points[name]
        low, median, high = np.quantile(np.array(runs), [.25, .5, .75], axis=0)
        axes[0].plot(minutes, median, plot.MARKERS[6 + i] + plot.LINE_STYLES[i], label=label, markersize=15 + i)
        for ax in axes:
            ax.fill_between(minutes, low, high, alpha=plot.SHADE)


def draw_tabular_panel(points: dict, best: float, dataset: str, out_dir: str) -> str:
    from matplotlib.ticker import FuncFormatter
    panel = TABULAR_PANELS[dataset]
    fig, ax = plot.plt.subplots(figsize=panel["figure_size"])
    draw_lines([ax], points)
    auc, seconds = panel["knas"]
    ax.plot(seconds / 60, auc, "s", color="C4", label="KNAS (Training-Free)", markersize=14)  # its colour in (d-f)
    ax.set_xscale("log")
    ax.grid()
    ax.set_xlabel(r"Response Time Threshold $T_{max}$ (min)", fontsize=plot.TICK_SIZE)
    ax.set_ylabel(f"Test AUC on {panel['y_name']}", fontsize=plot.TICK_SIZE)
    ax.axhline(best, color='r', linestyle='-', label='Global Best Accuracy')
    ticks = [0.01, 0.1, 1, 10, 100, 1000, 10000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'$10^{{{int(np.log10(tick))}}}$' for tick in ticks])
    ax.set_ylim(*panel["y_lim"])
    ax.set_xlim(*panel["x_lim"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: '{:.2f}'.format(value)))
    fig.tight_layout()
    return plot.save(fig, os.path.join(out_dir, f"fig8_{dataset}.pdf"))


def draw_image_panel(points: dict, best: float, dataset: str, out_dir: str) -> str:
    """The y-axis is broken in two: the weight-sharing methods are far below everything else."""
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    panel = IMAGE_PANELS[dataset]
    fig, (upper, lower) = plot.plt.subplots(2, 1, sharex=True, dpi=100, gridspec_kw={'height_ratios': [6, 1]})
    draw_lines([upper, lower], points)
    for marker, (label, accuracy, seconds) in zip(plot.MARKERS, OTHER_PAPERS[dataset]):
        (lower if accuracy < panel["split"] else upper).plot(seconds / 60, accuracy, marker, label=label, markersize=14)
    upper.set_ylim(*panel["upper"])
    lower.set_ylim(*panel["lower"])
    upper.spines['bottom'].set_visible(False)
    lower.spines['top'].set_visible(False)
    # the marks of the break
    mark = dict(marker=[(-1, -.85), (1, .85)], markersize=15, linestyle='none', color='r', mec='r', mew=1, clip_on=False)
    upper.plot([0, 1], [0, 0], transform=upper.transAxes, **mark)
    lower.plot([0, 1], [1, 1], transform=lower.transAxes, **mark)
    lower.set_xscale("log")
    upper.grid()
    lower.grid()
    lower.set_xlabel(r"Response Time Threshold $T_{max}$ (min)", fontsize=plot.TICK_SIZE)
    upper.set_ylabel(f"Test Acc on {panel['y_name']}", fontsize=plot.TICK_SIZE)
    upper.yaxis.set_major_locator(MaxNLocator(nbins=4))
    upper.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    lower.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    upper.axhline(best, color='r', linestyle='-', label='Global Best Acc/AUC')
    upper.set_xlim([None, 5000])
    plot.save_legend(fig, os.path.join(out_dir, "fig8_legend.pdf"), LEGEND)
    return plot.save(fig, os.path.join(out_dir, f"fig8_{dataset}.pdf"))


def draw_panel(lines: dict, dataset: str, out_dir: str, keep_best: str = KEEP_BEST_OF_THE_PAPER) -> str:
    draw = draw_tabular_panel if dataset in TABULAR_DATASETS else draw_image_panel
    return draw(points_of_panel(lines, dataset, keep_best), lines["best"], dataset, out_dir)


# ---------------------------------------------------------------- the commands of reproduce.py
def main(dataset: str, opt) -> None:
    """Writes the result files and the panel, prints the drawn points and checks them against the numbers of
    the paper (fig8_expected.json). With --runs other than the paper's, the files go to out/runs_<n>/ and
    nothing is checked."""
    from experiments import fig8_check
    runs = opt.runs or RUNS[dataset]
    as_paper = runs == RUNS[dataset]
    result_dir = OUT if as_paper else os.path.join(OUT, f"runs_{runs}")
    os.makedirs(result_dir, exist_ok=True)
    # Training-Based MS: made once, it does not depend on --runs
    if not os.path.exists(training_based_file(result_dir, dataset)):
        write_json(training_based_file(result_dir, dataset), quiet(run_training_based, dataset, opt.data, opt.jobs))
    result = quiet(run_two_phase, dataset, opt.data, runs, opt.jobs)
    write_json(result_file(result_dir, dataset), result)
    plot.draw(draw_panel, lines_of_result(result_dir, dataset), dataset, result_dir)

    figure = fig8_check.figure_now(dataset, result_dir)
    print(f"\n## Fig 8 {dataset}: {runs} runs, {len(result['budgets_min'])} time budgets -> {result_file(result_dir, dataset)}")
    fig8_check.print_figure(dataset, figure)
    found = fig8_check.check([dataset], opt.data, result_dir) if as_paper else None
    print("    -> not compared with fig8_expected.json (other number of runs)" if found is None else
          "    -> same as the numbers of the paper (fig8_expected.json)" if not found else
          f"    -> {len(found)} DIFFERENCES from fig8_expected.json:\n       " + "\n       ".join(found[:20]))


def need_result_files(dataset: str, opt) -> None:
    """Figure 9(b) and the speed-ups read the result files of Figure 8. If they are not there yet, they are
    made first (benchmark lookup, a few minutes), with the runs of the paper."""
    if not has_result_files(dataset, OUT):
        print(f"\n## no result files of Fig. 8 for {dataset} yet: making them first", flush=True)
        main(dataset, argparse.Namespace(**{**vars(opt), "runs": None}))


def speedup_main(dataset: str, opt) -> None:
    from experiments import fig8_check
    need_result_files(dataset, opt)
    out = speedup(OUT, dataset, TARGETS[dataset])
    expected = fig8_check.read_expected()[dataset]["figure"]["speedup"]
    same = not fig8_check.differences(expected, {key: out[key] for key in expected})
    print(f"\n## Speed-up {dataset} at {out['target']:.2f}%: Training-Based MS {out['training_based_min']:.1f} min / "
          f"2Phase-MS {out['two_phase_min']:.2f} min = {out['speedup']:.2f}x  ({'same as' if same else 'DIFFERENT from'} "
          f"the paper's {expected['speedup']:.2f}x)")
    write_json(os.path.join(OUT, f"fig8_{dataset}_speedup.json"), out, indent=1)
    if opt.scan:
        print("   at the levels the median of 2Phase-MS reaches:")
        for level in levels(OUT, dataset):
            row = speedup(OUT, dataset, level)
            print(f"    {level:6.2f}: 2Phase-MS {row['two_phase_min']:9.2f} min, Training-Based MS "
                  f"{row['training_based_min']:9.1f} min -> {row['speedup']:8.2f}x")
