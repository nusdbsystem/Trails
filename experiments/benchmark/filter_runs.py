"""
Runs of the filtering phase on a benchmark, made by looking the scores up. No model is built or scored.

Each run explores models with regularized evolution guided by JacFlow, with the classes the system uses in
its filtering phase (SampleController, RegularizedEASampler) and the score lookup of the simulated evaluator
(SimulateScore). The model scored at each step, its score and the time are stored as a FilterTrace
(src/benchmark/store.py) in

    <base_dir>/benchmark/filter_traces/<search space>_<dataset>.npz

which the simulated model selection reads (filtering_query in src/filtering/runner.py): a
search of N models is the first N steps of a run, so each run is made once and serves every time budget.

    python experiments/benchmark/filter_runs.py --base_dir ../exp_data --workers 16

makes the runs of the six datasets of Figure 8: 100 runs on CIFAR-10, CIFAR-100 and ImageNet16-120
(NAS-Bench-201), 50 runs on Frappe, Diabetes and Criteo (the tabular benchmark). A few minutes on 16 cores.
The commands of Figure 8 and Figure 14 make the file of a dataset themselves when it is missing (make_if_missing).

Rules of a run
  - Run r starts from random.seed(r): the runs do not depend on each other, on their order or on --workers.
  - A step is one model scored. The default number of steps:
      NAS-Bench-201   the number of models of the space, so that every budget the coordinator can plan
                      (up to N = 15,600) can be looked up;
      tabular         search_limit (src/filtering/runner.py): 100,000 on Frappe and Diabetes,
                      10,000 on Criteo. From that many models on, the system does not search any more.
  - The search can come back to a model it has scored before. That is a step like any other: the system
    scores the model again.
  - A model that has no stored score cannot be scored here: another one is drawn and no step is counted.
    (625 models of NAS-Bench-201 have no scores on CIFAR-100 and ImageNet16-120.)
  - Seconds of scoring a model: on the image benchmarks guess_score_time(...), drawn anew for each model;
    on the tabular benchmark the constant the coordinator plans with (GTMLP.get_score_one_model_time("cpu")).
"""
import sqlite3  # must be loaded before torch in some conda environments
import argparse
import multiprocessing
import os
import random
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

from src.config import IMAGE_DATASETS, TABULAR_DATASETS, for_dataset

DATASETS = IMAGE_DATASETS + TABULAR_DATASETS
# runs per search space, as at the time of the paper
DEFAULT_RUNS = {"nasbench201": 100, "nasbench101": 100, "mlp_sp": 50}
# steps of a run on the image benchmarks at the time of the paper; on the tabular benchmark: search_limit
DEFAULT_STEPS = {"nasbench201": 15625, "nasbench101": 8000}

_SHARED = {}  # what the worker processes inherit: arguments, search space, score lookup, number of steps


def explore(run: int):
    """One run of the filtering phase: (model id, score, seconds since the start) of each step."""
    from src.common.constant import CommonVars, Config
    from src.filtering.search.controller import SampleController
    from src.filtering.search.regularized_ea import RegularizedEASampler
    from src.benchmark.image import guess_score_time
    from src.benchmark.tabular import GTMLP

    cfg, space, scores, steps = _SHARED["cfg"], _SHARED["space"], _SHARED["scores"], _SHARED["steps"]
    tabular = cfg.search_space == Config.MLPSP
    seconds_per_model = GTMLP(cfg.dataset).get_score_one_model_time("cpu") if tabular else None
    random.seed(run)
    sampler = SampleController(RegularizedEASampler(
        space, population_size=cfg.filtering.population_size, sample_size=cfg.filtering.sample_size))

    model_id = []
    score = np.zeros(steps, dtype=np.float64)
    seconds = np.zeros(steps, dtype=np.float64)
    now = 0.0
    step = 0
    while step < steps:
        arch_id, _ = sampler.sample_next_arch()
        try:
            model_score = scores.query_jacflow_score(str(arch_id))
        except KeyError:
            continue  # no stored score for this model
        sampler.fit_sampler(str(arch_id), model_score)
        now += seconds_per_model if tabular else guess_score_time(cfg.search_space, cfg.dataset)
        model_id.append(str(arch_id))
        score[step], seconds[step] = model_score[CommonVars.JACFLOW], now
        step += 1
    # the models of the image benchmarks are numbered; a tabular model is named after its layers
    model_id = np.array(model_id) if tabular else np.array([int(ele) for ele in model_id], dtype=np.int32)
    return model_id, score, seconds, sampler.get_current_top_k_models(400)


def explore_dataset(dataset: str, base_dir: str, search_space: str = None,
                    runs: int = None, steps: int = None, workers: int = 1):
    """
    Make the runs on one dataset and return them as a FilterTrace.
    :param search_space: None: the search space of the dataset in Figure 8
    """
    from src.filtering.runner import search_limit
    from src.benchmark.interface import SimulateScore
    from src.benchmark.store import FilterTrace
    from src.search_space.init_search_space import init_search_space

    cfg = for_dataset(dataset, base_dir)
    if search_space is not None:
        cfg.search_space = search_space
    space = init_search_space(cfg)
    space.load()
    _SHARED.update(cfg=cfg, space=space, scores=SimulateScore(cfg.search_space, dataset),
                   steps=steps or DEFAULT_STEPS.get(cfg.search_space) or search_limit(space))
    runs = runs or DEFAULT_RUNS[cfg.search_space]

    if workers <= 1:
        results = [explore(run) for run in range(runs)]
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = pool.map(explore, range(runs), chunksize=1)

    trace = FilterTrace(
        model_id=np.stack([r[0] for r in results]),
        score=np.stack([r[1] for r in results]),
        time=np.stack([r[2] for r in results]),
        score_rule=f"JacFlow (src/filtering/jacflow.py); regularized evolution, population {cfg.filtering.population_size}, "
                   f"sample {cfg.filtering.sample_size}; run r starts from random.seed(r)")

    # the stored steps must give back the list the controller held at the end of each run
    for run, result in enumerate(results):
        _, kept, _ = trace.after(run, trace.steps, keep=400)
        if [str(ele) for ele in kept] != [str(ele) for ele in result[3]]:
            raise RuntimeError(f"run {run}: the stored steps do not give the controller's list of best models")
    return trace


def make_if_missing(dataset: str, base_dir: str, search_space: str, workers: int = 1) -> None:
    """The runs are made once and kept. If the file of this dataset is not there yet, it is made now."""
    from src.benchmark.store import FILTER_TRACES, file_of

    path = file_of(FILTER_TRACES, search_space, dataset)
    if not os.path.exists(path):
        print(f"{dataset}: no stored runs of the filtering phase yet; making them once with {workers} process(es) "
              f"-> {path}", flush=True)
        explore_dataset(dataset, base_dir, search_space, workers=workers).save_file(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="*", default=DATASETS, choices=DATASETS)
    parser.add_argument("--search_space", default=None, choices=list(DEFAULT_RUNS),
                        help="default: nasbench201 for the image datasets, mlp_sp for the tabular ones")
    parser.add_argument("--base_dir", default="../exp_data/", help="folder with benchmark/scores")
    parser.add_argument("--runs", type=int, default=None, help="default 100 (image), 50 (tabular); "
                                                               "run r starts from random.seed(r)")
    parser.add_argument("--steps", type=int, default=None, help="models scored in a run; default: see above")
    parser.add_argument("--workers", type=int, default=1, help="processes; the result does not depend on it")
    parser.add_argument("--out", default=None, help="write the file(s) to this folder instead of <base_dir>/benchmark")
    cli = parser.parse_args()

    os.environ.setdefault("base_dir", cli.base_dir)
    os.environ.setdefault("log_logger_folder_name", "log_filter_runs")
    os.environ.setdefault("log_file_name", "filter_runs.log")

    from src.benchmark.store import FILTER_TRACES, file_of

    for name in cli.dataset:
        begin = time.time()
        filter_trace = explore_dataset(name, cli.base_dir, cli.search_space, cli.runs, cli.steps, cli.workers)
        space_name = _SHARED["cfg"].search_space
        if cli.out is None:
            path = file_of(FILTER_TRACES, space_name, name)
        else:
            path = os.path.join(cli.out, f"{space_name}_{name}.npz")
        filter_trace.save_file(path)
        different = np.mean([len(set(row.tolist())) for row in filter_trace.model_id])
        print(f"{name}: {filter_trace.runs} run(s) of {filter_trace.steps} steps, {different:.0f} different models "
              f"and {filter_trace.time[:, -1].mean() / 60:.1f} min of scoring per run on average, "
              f"made in {time.time() - begin:.0f} s -> {path}")
