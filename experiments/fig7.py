"""
Figure 7: nine combinations of a training-free metric (JacFlow, SynFlow, SNIP) with a refinement algorithm
(SUCCHALF, SUCCREJCT, full training of every model).

    python experiments/reproduce.py fig7 [--dataset cifar10]

For each dataset, N = 10,000 models are explored: drawn at random from the models of the benchmark and scored.
The K = 100 models with the highest score of a metric go to the refinement phase, and the refinement algorithm
selects one of them. Reported for each combination: the performance of the selected model after full training,
the seconds of the filtering phase (N models scored) and the seconds of the refinement phase.
Scores, training results and training times are looked up in the benchmark tables; nothing is trained here.

Writes to experiments/out/: fig7_<dataset>.json (every run), fig7_<dataset>.pdf and fig7_legend.pdf.
A point of the figure is one combination: x = minutes of the filtering phase plus the refinement phase,
y = performance of the selected model after full training; of both, the median of the 100 runs.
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
from src.config import for_dataset

DATASETS = ["frappe", "criteo", "uci_diabetes", "cifar10", "cifar100", "ImageNet16-120"]
EXPLORE = 10000  # N
KEEP = 100  # K
RUNS = 100
# name in the figure, name of the score in the tables
METRICS = [("JacFlow", "jacflow"), ("SynFlow", "synflow"), ("SNIP", "snip")]
# name in the figure, name of the algorithm in the system
ALGORITHMS = [("SUCCHALF", "SUCCHALF"), ("SUCCREJCT", "SUCCREJCT"), ("Full Training", "UNIFORM")]
# the order the points are drawn in fixes the marker and the colour of each combination
ORDER = [f"{metric} + {algorithm}" for metric, _ in METRICS for algorithm, _ in ALGORITHMS]
LEGEND = ["SynFlow + Full Training", "SynFlow + SUCCREJCT", "SynFlow + SUCCHALF",
          "SNIP + Full Training", "SNIP + SUCCREJCT", "SNIP + SUCCHALF",
          "JacFlow + Full Training", "JacFlow + SUCCREJCT", "JacFlow + SUCCHALF"]
# dataset -> its name in the figure
PANELS = {"frappe": "FRAPPE", "criteo": "CRITEO", "uci_diabetes": "DIABETES",
          "cifar10": "C10", "cifar100": "C100", "ImageNet16-120": "IN16"}


def run_dataset(dataset: str, base_dir: str, explore: int = EXPLORE, keep: int = KEEP, runs: int = RUNS) -> dict:
    """
    :param explore: N, the number of models scored in the filtering phase. They are drawn at random, without
                    replacement, from the models that have the scores of all three metrics. 0: all of them.
    :param keep: K, the number of models passed to the refinement phase.
    :param runs: run r draws its N models with seed r.
    """
    from src.common.constant import Config
    from src.model_selection import RunModelSelection
    from src.benchmark.image import Gt201, ImgScoreQueryApi, guess_score_time
    from src.benchmark.tabular import GTMLP

    cfg = for_dataset(dataset, base_dir)
    tabular = cfg.search_space == Config.MLPSP
    if tabular:
        api = GTMLP(dataset)
        scores, jacflow, trained = api.mlp_score, api.mlp_jacflow, set(api.get_all_trained_model_ids())
    else:
        api = ImgScoreQueryApi(Config.NB201, dataset)
        scores, jacflow, trained = api.data, api.jacflow, set(Gt201().get_all_trained_model_ids())

    # models that can be explored: trained in the benchmark and scored by every metric used here
    needed = ("synflow", "nas_wot", "snip")
    pool = [m for m in scores if m in trained and all(name in scores[m] for name in needed)]

    def score_of(metric):
        if metric == "jacflow":
            return lambda m: jacflow[m]
        return lambda m: float(scores[m][metric])

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=True)
    result = {
        "dataset": dataset, "search_space": cfg.search_space,
        "epochs_of_full_training": cfg.refinement.epoch, "first_round_epochs": 1,
        "models_to_draw_from": len(pool), "explore": None, "keep": keep, "runs": runs,
        "score_seconds_per_model": [], "filter_seconds": [],
        "combinations": {name: {"performance": [], "refine_seconds": [], "refine_epochs": [], "selected": []}
                         for name in ORDER},
    }
    for run in range(runs):
        if explore and explore < len(pool):
            # the legacy generator of NumPy gives the same draw in every NumPy version
            explored = [pool[i] for i in np.random.RandomState(run).permutation(len(pool))[:explore]]
        else:
            explored = pool
        result["explore"] = len(explored)

        # seconds to score one model: a measured constant (tabular), or drawn from the measured range (images)
        random.seed(run)
        t1 = api.get_score_one_model_time("cpu") if tabular else guess_score_time(Config.NB201, dataset)
        result["score_seconds_per_model"].append(t1)
        result["filter_seconds"].append(len(explored) * t1)

        for metric_label, metric in METRICS:
            top = sorted(explored, key=score_of(metric), reverse=True)[:keep]
            for alg_label, alg in ALGORITHMS:
                # SUCCHALF and SUCCREJCT start with one epoch per model; full training gives every model all epochs
                first_round = cfg.refinement.epoch if alg == Config.UNIFORM else 1
                selected, performance, epochs_used, seconds = rms.refinement_phase(
                    U=first_round, k_models=top, alg_name=alg)
                out = result["combinations"][f"{metric_label} + {alg_label}"]
                out["performance"].append(float(performance))
                out["refine_seconds"].append(float(seconds))
                out["refine_epochs"].append(int(epochs_used))
                out["selected"].append(str(selected))
    return result


def points_of(result: dict) -> list:
    """[[combination, performance, seconds of both phases]]: for each of the two, the median of the runs."""
    filtering = np.array(result["filter_seconds"])
    return [[name, float(np.median(result["combinations"][name]["performance"])),
             float(np.median(filtering + np.array(result["combinations"][name]["refine_seconds"])))]
            for name in ORDER]


def in_percent(performance: float) -> float:
    """AUC is stored between 0 and 1, accuracy in percent."""
    return performance * 100 if performance < 1 else performance


def draw(points: list, dataset: str, out_dir: str) -> str:
    """points: [[combination, performance, seconds]] in the order of ORDER"""
    from matplotlib.ticker import FuncFormatter
    plt = plot.plt

    panel = PANELS[dataset]
    is_image = panel in ("C10", "C100", "IN16")
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for marker, (name, performance, seconds) in zip(plot.MARKERS, points):
        # two combinations are drawn larger so that they stay visible behind the points drawn after them
        large = (name == 'JacFlow + Full Training' and panel == "CRITEO") or name == 'JacFlow + SUCCREJCT'
        ax.plot(seconds / 60, in_percent(performance), marker, label=name, markersize=30 if large else 20)
    if is_image:
        ax.set_xscale("log")
    ax.grid()
    ax.set_xlabel("Total Time of Two Phases (min)", fontsize=plot.TICK_SIZE)
    ax.set_ylabel(f"Test Acc on {panel}" if is_image else f"Test AUC on {panel}", fontsize=plot.TICK_SIZE)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: '{:.3f}'.format(value)))
    plot.save_legend(fig, os.path.join(out_dir, "fig7_legend.pdf"), LEGEND)
    return plot.save(fig, os.path.join(out_dir, f"fig7_{dataset}.pdf"))


def main(dataset: str, opt) -> None:
    result = quiet(run_dataset, dataset, opt.data, runs=opt.runs or RUNS)
    write_json(os.path.join(OUT, f"fig7_{dataset}.json"), result, indent=1)
    points = points_of(result)
    print(f"\n## Fig 7 {dataset}: {result['explore']} of {result['models_to_draw_from']} models explored, "
          f"{result['keep']} kept, {result['epochs_of_full_training']} epochs, median of {result['runs']} runs\n"
          f"{'combination':28s}{'performance':>12s}{'minutes':>10s}")
    for name, performance, seconds in points:
        print(f"{name:28s}{in_percent(performance):12.3f}{seconds / 60:10.1f}")
    plot.draw(draw, points, dataset, OUT)
