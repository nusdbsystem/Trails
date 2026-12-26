"""
Figure 12: scalability of the two phases on Criteo with 1, 2, 4 and 8 workers.

    python experiments/reproduce.py fig12

(a) Time of the filtering phase to reach the highest JacFlow score with 1, 2, 4 and 8 CPUs. A coordinator runs
    the search strategy of the filtering phase (asynchronous regularized evolution) and gives every free worker
    the next model to score. A worker is busy with a model for as long as scoring this model took when it was
    measured:
        score     JacFlow of the Criteo models from the benchmark, as in Table 2 and Figure 8
        seconds   the log of scoring each of the 10,000 models once on a CPU, mean 24 ms
                  (measured/fig12a_criteo_scoring_seconds.json)
    The workers are clocks, not processes: the worker that finishes first reports its score, the coordinator
    updates the search strategy with it and hands this worker the next model. Repeating a run gives the same
    run. 20 runs for each number of workers, 9,900 models per run. Drawn: the highest score found so far
    against the time, median of the runs and the band from the 25% to the 75% quantile.

(b) Time of the refinement phase to train 40 models with SUCCHALF on 1, 2, 4 and 8 GPUs, on the training
    records of the benchmark. SUCCHALF (eta = 3) trains the 40 models for 1 epoch, the best 13 for 3 epochs and
    the best 4 for 9 epochs. In every round the models are dealt out to the workers at random; each worker
    trains its models one after the other, taking the seconds the benchmark recorded for them, and the round
    ends when the slowest worker is done.

Writes to experiments/out/: fig12a_runs.json (every run of (a)), fig12a.pdf, fig12b.pdf and the numbers of both
panels, fig12.json.
"""
import heapq
import math
import os
import random
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import plot
from experiments.common import MEASURED, OUT, quiet, read_json, write_json

DATASET = "criteo"
WORKERS = [1, 2, 4, 8]
ETA = 3
# (a)
RUNS = 20
MODELS = 9900  # scored in one run; the search space has 10,000
QUANTILES = (.25, .5, .75)  # of the runs: lower edge of the band, line, upper edge
X_MAX, Y_MIN = 15, 19.5  # what the panel shows: seconds on the x-axis, lowest score on the y-axis
# (b)
K = 40
SEED = 11


# ---------------------------------------------------------------- (a)
def scoring_seconds() -> dict:
    """{model id: seconds to score it} = model initialization + data retrieval and preprocessing + computation"""
    log = read_json(os.path.join(MEASURED, "fig12a_criteo_scoring_seconds.json"))
    parts = zip(log["track_io_model_init"], log["track_io_data_retrievel"], log["track_io_data_preprocess"],
                log["track_compute"])
    return {model_id: sum(seconds) for model_id, seconds in zip(log["model_id"], parts)}


def filtering_run(workers: int, scores: dict, seconds: dict, search_space, seed: int) -> dict:
    """One filtering phase with `workers` workers.
    Returns the times at which a higher score was found, these scores, and the time the last model was scored."""
    from src.filtering.search.controller import SampleController
    from src.filtering.search.regularized_ea import AsyncRegularizedEASampler

    random.seed(seed)
    sampler = SampleController(AsyncRegularizedEASampler(search_space, population_size=10, sample_size=3))
    busy = []  # one entry per worker: (time it finishes its model, worker, model id, model)

    def hand_out(worker: int, now: float):
        model_id, model = sampler.sample_next_arch()
        heapq.heappush(busy, (now + seconds[model_id], worker, model_id, model))

    for worker in range(workers):
        hand_out(worker, 0.0)
    handed_out = workers
    times, best = [], []
    while busy:
        now, worker, model_id, model = heapq.heappop(busy)
        if not best or scores[model_id] > best[-1]:
            times.append(now)
            best.append(scores[model_id])
        sampler.fit_sampler(arch_id=model_id, arch_micro=model, alg_score={"jacflow": scores[model_id]}, is_sync=False)
        if handed_out < MODELS:
            hand_out(worker, now)
            handed_out += 1
    return {"time": times, "score": best, "end": now}


def filtering_runs(base_dir: str) -> dict:
    """{"1 CPU": [the 20 runs], "2 CPUs": ...}"""
    from src.config import for_dataset
    from src.benchmark.tabular import GTMLP
    from src.search_space.init_search_space import init_search_space

    scores, seconds = GTMLP(DATASET).mlp_jacflow, scoring_seconds()
    search_space = init_search_space(for_dataset(DATASET, base_dir))
    return {f"{workers} CPU" + ("s" if workers > 1 else ""):
                [filtering_run(workers, scores, seconds, search_space, seed) for seed in range(RUNS)]
            for workers in WORKERS}


def time_to_reach(one_run: dict, score: float) -> float:
    """Seconds until the run has found a model with at least this score; inf if it never does."""
    reached = [t for t, s in zip(one_run["time"], one_run["score"]) if s >= score]
    return reached[0] if reached else float("inf")


def quantile_of_runs(values, q: float):
    """The value of the run at position q when the runs are ordered by `values` (20 runs: the 5th, 10th or 15th)."""
    return np.sort(values, axis=0)[int(q * (len(values) - 1))]


def seconds_to_highest(runs_of: dict) -> dict:
    """{"1 CPU": seconds until the line of the figure reaches the highest score, ...}; the line is at the highest
    score once more than half of the runs have found it."""
    highest = max(r["score"][-1] for runs in runs_of.values() for r in runs)
    return {name: float(-quantile_of_runs([-time_to_reach(r, highest) for r in runs], .5))
            for name, runs in runs_of.items()}


def draw_filtering(runs_of: dict, out_dir: str) -> str:
    grid = np.linspace(0, X_MAX, 1000)
    fig, ax = plot.plt.subplots(figsize=(6.5, 4))
    for (name, runs), line in zip(runs_of.items(), ['-.', '--', ':', '-']):
        # the highest score each run has found at each point of the grid; nothing yet counts as the lowest
        found = np.full((len(runs), len(grid)), -np.inf)
        for i, r in enumerate(runs):
            at = np.searchsorted(r["time"], grid, side="right") - 1
            found[i, at >= 0] = np.array(r["score"])[at[at >= 0]]
        low, median, high = (quantile_of_runs(found, q) for q in QUANTILES)
        ax.fill_between(grid, low, high, alpha=0.1)
        ax.plot(grid, median, line, label=name, linewidth=4)
    ax.grid()
    ax.set_xlabel("Total Time of the Filtering Phase (s)", fontsize=20)
    ax.set_ylabel("JacFlow Score", fontsize=20)
    ax.set_ylim(Y_MIN, None)
    ax.set_xlim(None, X_MAX)
    ax.legend(fontsize=15, ncol=1, loc='lower right')
    ax.tick_params(axis='both', labelsize=20)
    return plot.save(fig, os.path.join(out_dir, "fig12a.pdf"))


# ---------------------------------------------------------------- (b)
def random_models(num_models: int) -> list:
    from src.search_space.mlp.space import DEFAULT_LAYER_CHOICES_10
    models = []
    while len(models) < num_models:
        model = "-".join(str(random.choice(DEFAULT_LAYER_CHOICES_10)) for _ in range(4))
        if model not in models:
            models.append(model)
    return models


def deal_out(models: list, workers: int) -> list:
    """The models in random order, cut into `workers` parts of equal size (the first parts get the remainder)."""
    random.shuffle(models)
    size, remainder = divmod(len(models), workers)
    parts, start = [], 0
    for worker in range(workers):
        end = start + size + (1 if worker < remainder else 0)
        parts.append(models[start:end])
        start = end
    return parts


def train_round(api, workers: int, models: list, epochs: int) -> tuple:
    """Returns the models from the lowest validation AUC to the highest, and the seconds of the round."""
    results, seconds = [], 0
    for part in deal_out(models, workers):
        trained = [api.get_valid_auc(model, epochs) for model in part]
        results += [(auc, model) for (auc, _), model in zip(trained, part)]
        seconds = max(seconds, sum(time for _, time in trained))  # the round waits for the slowest worker
    return [model for _, model in sorted(results)], seconds


def refinement_seconds(api, workers: int, models: list) -> float:
    total = 0
    for round_index in range(int(math.log(len(models), ETA))):
        ranked, seconds = train_round(api, workers, models, ETA ** round_index)
        total += seconds
        models = ranked[-int(len(models) / ETA):]
    return total


def refinement_seconds_of_workers() -> dict:
    """{number of GPUs: seconds}"""
    from src.benchmark.tabular import GTMLP
    api = GTMLP(DATASET)
    random.seed(SEED)
    models = random_models(K)
    return {workers: refinement_seconds(api, workers, models) for workers in WORKERS}


def draw_refinement(seconds: dict, out_dir: str) -> str:
    from matplotlib.ticker import FuncFormatter
    fig, ax = plot.plt.subplots(figsize=(6.5, 4))
    ax.plot(list(seconds), list(seconds.values()), '-.o', linewidth=4, markersize=20)
    ax.grid()
    ax.set_xlabel("GPU Number", fontsize=20)
    ax.set_ylabel("Total Time of the \n Refinement Phase (s)", fontsize=20)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x * 1e-3)}k" if x >= 1000 else str(int(x))))
    ax.set_xticks(list(seconds))
    ax.tick_params(axis='both', labelsize=20)
    return plot.save(fig, os.path.join(out_dir, "fig12b.pdf"))


# ---------------------------------------------------------------- the command of reproduce.py
def main(_, opt) -> None:
    runs_of = quiet(filtering_runs, opt.data)
    write_json(os.path.join(OUT, "fig12a_runs.json"), runs_of)
    filtering = seconds_to_highest(runs_of)
    print(f"\n## Fig 12a: seconds until the median of {RUNS} runs reaches the highest JacFlow score on Criteo\n"
          f"{'':10s}{'seconds':>10s}{'faster than 1 CPU':>20s}")
    for name in filtering:
        print(f"{name:10s}{filtering[name]:10.1f}{filtering['1 CPU'] / filtering[name]:19.1f}x")
    plot.draw(draw_filtering, runs_of, OUT)

    refinement = refinement_seconds_of_workers()
    print(f"\n## Fig 12b: seconds to train {K} Criteo models with SUCCHALF\n"
          f"{'':10s}{'seconds':>10s}{'faster than 1 GPU':>20s}")
    for workers in refinement:
        print(f"{str(workers) + ' GPU' + ('s' if workers > 1 else ''):10s}{refinement[workers]:10.0f}"
              f"{refinement[1] / refinement[workers]:19.1f}x")
    plot.draw(draw_refinement, refinement, OUT)
    write_json(os.path.join(OUT, "fig12.json"),
               {"12a": filtering, "12b": {str(workers): float(s) for workers, s in refinement.items()}}, indent=1)
