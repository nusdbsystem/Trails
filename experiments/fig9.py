"""
Figure 9: what a selection costs on the three tabular datasets.

    python experiments/reproduce.py fig9

(a) Query latency of TRAILS with the two phases placed on CPU only, on GPU only, or the filtering phase on CPU
    and the refinement phase on GPU (hybrid, the placement of TRAILS). A calculation, not a timed run: for the
    workload of Section 6.4, N = 1500 models scored in the filtering phase and the best K = 15 refined,

        latency = N * t1(device of the filtering phase) + epochs * t2(device of the refinement phase)

    t1 and t2 are the measured seconds per scored model and per training epoch
    (src/benchmark/tabular.py). `epochs` is what SUCCHALF of the system trains for K models when it
    starts with 1 epoch per model (SuccessiveHalving.pre_calculate_epoch_required): 30 epochs on Criteo
    and Frappe; 15 on Diabetes, where a model is fully trained after 1 epoch.
    "GPU time saved" by the hybrid placement = GPU time of GPU-only (both phases) / GPU time of hybrid
    (refinement).

(b) GPU time until a target validation AUC is reached, Training-Based MS against TRAILS, from the result files
    of Figure 8 (made first if they are missing).
      Training-Based MS  trains on the GPU all the time: its GPU time is the first time at which its median
                         reaches the target.
      TRAILS             the smallest time budget with which the median of 2Phase-MS reaches the target; of
                         this budget only the refinement phase runs on the GPU: the seconds the coordinator
                         plans for it (the filtering phase runs on the CPU).
    "Reaches the target" is the rule of the speed-ups, with the same targets (experiments/fig8.py):
    98.00% on Frappe, 67.10% on Diabetes, 80.30% on Criteo (Section 6.4).

Writes to experiments/out/: fig9a.pdf, fig9b.pdf and the numbers of both panels, fig9.json.
"""
import sqlite3  # must be loaded before torch in some conda environments
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import fig8, plot
from experiments.common import OUT, quiet, write_json

DATASETS = ["criteo", "frappe", "uci_diabetes"]  # in the order of the figure
NAMES = {"criteo": "Criteo", "frappe": "Frappe", "uci_diabetes": "Diabetes"}
N = 1500
K = 15
U = 1
ETA = 3


# ---------------------------------------------------------------- (a)
def phase_seconds(dataset: str, filtering_device: str, refinement_device: str, n: int = N, k: int = K) -> tuple:
    """Seconds of the filtering phase and of the refinement phase on the given devices ("cpu" or "gpu")."""
    from src.refinement.succhalf import SuccessiveHalving
    from src.benchmark.tabular import GTMLP, MAX_EPOCH

    api = GTMLP(dataset)
    epochs = SuccessiveHalving.pre_calculate_epoch_required(k, U, ETA, MAX_EPOCH[dataset])
    return n * api.get_score_one_model_time(filtering_device), epochs * api.get_train_one_epoch_time(refinement_device)


def latencies(dataset: str) -> list:
    """[CPU only, GPU only, hybrid] seconds."""
    return [sum(phase_seconds(dataset, "cpu", "cpu")), sum(phase_seconds(dataset, "gpu", "gpu")),
            sum(phase_seconds(dataset, "cpu", "gpu"))]


def gpu_time_saved(dataset: str) -> float:
    return sum(phase_seconds(dataset, "gpu", "gpu")) / phase_seconds(dataset, "cpu", "gpu")[1]


def draw_placement(seconds: dict, out_dir: str) -> str:
    """seconds: {dataset: [CPU only, GPU only, hybrid]}"""
    fontsize, width = 23, 0.25
    index = np.arange(len(DATASETS))
    fig, ax = plot.plt.subplots(figsize=(6.4, 4))
    ax.grid()
    for i, label in enumerate(['TRAILS-CPU', 'TRAILS-GPU', 'TRAILS']):
        ax.bar(index + (i - 1) * width, [seconds[dataset][i] for dataset in DATASETS], width, alpha=0.8,
               color=plot.BAR_COLORS[i], hatch=plot.BAR_HATCHES[i], edgecolor='black', label=label)
    ax.set_ylabel('Query Latency (s)', fontsize=fontsize)
    ax.set_xticks(index)
    ax.set_xticklabels([NAMES[dataset] for dataset in DATASETS], fontsize=fontsize)
    ax.set_yscale('log')
    ax.set_ylim(ymax=19999)
    ax.tick_params(axis='both', labelsize=fontsize)
    fig.tight_layout()
    ax.legend(fontsize=17, loc='upper right', ncol=1)
    return plot.save(fig, os.path.join(out_dir, "fig9a.pdf"))


# ---------------------------------------------------------------- (b)
def planned_refinement_seconds(dataset: str, base_dir: str, budget_seconds: float) -> float:
    """The GPU seconds of a selection: what the coordinator plans for the refinement phase with this budget."""
    from src.config import for_dataset
    from src import coordinator
    from src.refinement.succhalf import SuccessiveHalving
    from src.benchmark.tabular import GTMLP
    from src.search_space.init_search_space import init_search_space

    cfg = for_dataset(dataset, base_dir)
    space = init_search_space(cfg)
    api = GTMLP(dataset)
    t1, t2 = api.get_score_one_model_time("cpu"), api.get_train_one_epoch_time("gpu")
    plan = quiet(coordinator.schedule, dataset, SuccessiveHalving(space, dataset, ETA, t2, cfg=cfg),
                 budget_seconds, t1, t2, 1, space, 100)
    return plan[4]


def gpu_seconds(dataset: str, base_dir: str, result_dir: str) -> dict:
    """GPU seconds of the two systems until the target of the dataset is reached, and the budget TRAILS needs."""
    reached = fig8.speedup(result_dir, dataset, fig8.TARGETS[dataset])
    trails = planned_refinement_seconds(dataset, base_dir, reached["two_phase_min"] * 60)
    training_based = reached["training_based_min"] * 60
    return {"target": fig8.TARGETS[dataset], "training_based": training_based, "trails": trails,
            "trails_budget": reached["two_phase_min"] * 60, "reduced_by": training_based / trails}


def draw_gpu_time(seconds: dict, out_dir: str) -> str:
    """seconds: {dataset: result of gpu_seconds}"""
    fontsize, width = 20, 0.25
    index = np.arange(len(DATASETS))
    fig, ax = plot.plt.subplots(figsize=(6.4, 4))
    ax.grid()
    for i, (key, label) in enumerate((("training_based", 'Training-Based MS'), ("trails", 'TRAILS'))):
        ax.bar(index + (i - 1) * width, [seconds[dataset][key] for dataset in DATASETS], width, alpha=0.8,
               color=plot.BAR_COLORS[i], hatch=plot.BAR_HATCHES[i], edgecolor='black', label=label)
    ax.set_ylabel('GPU time (s)', fontsize=fontsize)
    ax.set_xticks(index - width / 2)
    ax.set_xticklabels([NAMES[dataset] for dataset in DATASETS], fontsize=fontsize)
    ax.set_yscale('log')
    ax.set_ylim(ymin=20, ymax=10 ** 6 * 2)
    ax.set_yticks([10 ** e for e in range(2, 7)])
    for i, dataset in enumerate(DATASETS):
        high, low = seconds[dataset]["training_based"], seconds[dataset]["trails"]
        ax.annotate('', xy=(i + 0.1, low), xytext=(i + 0.1, high),
                    arrowprops=dict(arrowstyle='<->', color='#FF2600', lw=2))
        ax.text(i + 0.13, (high * low) ** 0.5, f"{high / low:.2f}x", color='#FF2600', fontsize=15, va='center')
    ax.set_xlim(right=len(DATASETS) - 1 + 0.65)
    ax.legend(fontsize=fontsize - 2, loc='upper right')
    ax.tick_params(axis='both', labelsize=fontsize)
    fig.tight_layout()
    return plot.save(fig, os.path.join(out_dir, "fig9b.pdf"))


# ---------------------------------------------------------------- the command of reproduce.py
def main(_, opt) -> None:
    print(f"\n## Fig 9a (calculated, K = {K}): seconds with each placement, and the GPU time the hybrid one saves\n"
          f"{'':14s}{'CPU only':>11s}{'GPU only':>11s}{'hybrid':>11s}{'GPU time saved':>17s}")
    placement = {}
    for dataset in DATASETS:
        cpu, gpu, hybrid = latencies(dataset)
        placement[dataset] = {"cpu_only": cpu, "gpu_only": gpu, "hybrid": hybrid, "gpu_time_saved": gpu_time_saved(dataset)}
        print(f"{dataset:14s}{cpu:11.2f}{gpu:11.2f}{hybrid:11.2f}{placement[dataset]['gpu_time_saved']:16.2f}x")
    plot.draw(draw_placement, {dataset: latencies(dataset) for dataset in DATASETS}, OUT)

    print("\n## Fig 9b: GPU time until the target is reached")
    for dataset in DATASETS:
        fig8.need_result_files(dataset, opt)
    seconds = {dataset: gpu_seconds(dataset, opt.data, OUT) for dataset in DATASETS}
    for dataset, r in seconds.items():
        print(f"{dataset:14s} target {r['target']:.2f}%: Training-Based MS {r['training_based'] / 60:7.1f} min, "
              f"TRAILS {r['trails'] / 60:6.1f} min (of a budget of {r['trails_budget'] / 60:.2f} min) "
              f"-> {r['reduced_by']:.2f}x")
    plot.draw(draw_gpu_time, seconds, OUT)
    write_json(os.path.join(OUT, "fig9.json"), {"9a": placement, "9b": seconds}, indent=1)
