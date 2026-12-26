"""
Checks of the filtering phase when it is looked up instead of run (Figure 8):
the list of best models the controller keeps, the stored runs, and the rule for a search that is cut short.

    python model_selection/tests/test_filtering.py            (or: python -m pytest <this file>)

The first checks need no data. The last ones read the benchmark tables and are skipped when `base_dir` does
not point at exp_data.
"""
import os
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("log_logger_folder_name", tempfile.mkdtemp(prefix="trails_test_log_"))  # the system logs on import

from src.filtering.search.controller import RankedModels, SampleController
from src.benchmark.store import FilterTrace


class DrawWithRepeats:
    """Stands in for the search strategy: draws from a few models, so that models come up again."""

    def __init__(self, models: int, seed: int):
        self.rng = random.Random(seed)
        self.models = models

    def sample_next_arch(self, ranked_models):
        return str(self.rng.randrange(self.models)), None

    def fit_sampler(self, score):
        pass


def _search(steps: int, models: int, seed: int):
    """A made-up search through the real controller. Scores have few values, so that many are equal."""
    rng = random.Random(seed + 1000)
    score_of = {str(m): float(rng.randrange(12)) for m in range(models)}
    controller = SampleController(DrawWithRepeats(models, seed))
    ids, scores, lists = [], [], []
    for _ in range(steps):
        model, _ = controller.sample_next_arch()
        controller.fit_sampler(model, {"jacflow": score_of[model]})
        ids.append(int(model))
        scores.append(score_of[model])
        lists.append(list(controller.ranked_models))
    return controller, ids, scores, lists


def test_ranked_models_finds_positions_like_a_list():
    controller, _, _, _ = _search(steps=600, models=150, seed=3)
    ranked = controller.ranked_models
    assert isinstance(ranked, RankedModels)
    assert len(ranked) == len(set(ranked)), "a model is in the list twice"
    for model in ranked:
        assert ranked.index(model) == list.index(ranked, model)


def test_controller_keeps_each_model_once_and_later_ties_higher():
    controller, ids, scores, _ = _search(steps=600, models=150, seed=4)
    first = {}
    for step, model in enumerate(ids):
        first.setdefault(model, step)
    # ascending by score; of equal scores, the model that came up first is lower
    expected = [str(m) for m in sorted(first, key=lambda m: (scores[first[m]], first[m]))]
    assert list(controller.ranked_models) == expected


def test_stored_run_gives_the_controllers_list_after_any_number_of_steps():
    """What the simulated selection relies on: the first N steps of a stored run are a search of N steps."""
    runs = []
    for seed in (5, 6):
        _, ids, scores, lists = _search(steps=400, models=120, seed=seed)
        runs.append((ids, scores, lists))
    trace = FilterTrace(model_id=np.array([r[0] for r in runs], dtype=np.int32),
                        score=np.array([r[1] for r in runs]),
                        time=np.cumsum(np.ones((2, 400)), axis=1))
    for run, (ids, _, lists) in enumerate(runs):
        for n in (1, 2, 7, 50, 199, 400):
            for keep in (1, 5, 1000):
                last, best, seconds = trace.after(run, n, keep=keep)
                assert last == ids[n - 1] and seconds == float(n)
                assert [str(m) for m in best] == lists[n - 1][-keep:]


def test_stored_run_may_hold_tabular_model_names():
    ids = np.array([["8-16", "32-8", "8-16", "64-64"]])
    trace = FilterTrace(model_id=ids, score=np.array([[1.0, 3.0, 1.0, 2.0]]), time=np.array([[1.0, 2.0, 3.0, 4.0]]))
    last, best, seconds = trace.after(0, 4, keep=2)
    assert (last, best, seconds) == ("64-64", ["64-64", "32-8"], 4.0)
    assert isinstance(last, str) and all(isinstance(m, str) for m in best)


def _has_data():
    base = os.environ.get("base_dir")
    return bool(base) and os.path.isdir(os.path.join(base, "benchmark", "scores"))


def test_scoring_all_models_gives_the_best_of_the_table():
    if not _has_data():
        print("   (skipped: base_dir does not point at exp_data)")
        return
    from src.filtering.runner import filtering_score_all_query
    from src.benchmark.tabular import GTMLP

    api = GTMLP("criteo")
    models = len(api.mlp_jacflow)
    by_score = sorted(api.mlp_jacflow.values())
    for run in (0, 1):
        best, seconds = filtering_score_all_query("criteo", run, models, 100)
        assert len(set(best)) == 100
        assert [api.mlp_jacflow[m] for m in best] == by_score[-100:]       # the best one last
        assert abs(seconds - models * api.get_score_one_model_time("cpu")) < 1e-6
    # a larger N of the same run scores the models of a smaller N and more
    few, _ = filtering_score_all_query("criteo", 0, 2000, 2000)
    more, _ = filtering_score_all_query("criteo", 0, 5000, 5000)
    assert set(few) < set(more) and len(few) == 2000


def test_simulated_selection_follows_the_stored_run():
    """With a budget, the selection reads the first N steps of the stored run: its model is one of them."""
    if not _has_data():
        print("   (skipped: base_dir does not point at exp_data)")
        return
    from src.benchmark.store import FILTER_TRACES, file_of
    if not os.path.exists(file_of(FILTER_TRACES, "mlp_sp", "criteo")):
        print("   (skipped: no stored runs for Criteo; make them with experiments/benchmark/filter_runs.py)")
        return
    import contextlib
    import io
    from src.config import for_dataset
    from src.filtering.runner import search_limit, stored_filter_runs
    from src.model_selection import RunModelSelection

    cfg = for_dataset("criteo", os.environ["base_dir"])
    runner = RunModelSelection(cfg.search_space, cfg, is_simulate=True)
    assert search_limit(runner.search_space_ins) == 10000
    trace = stored_filter_runs(cfg.search_space, "criteo")
    assert trace.steps == 10000
    for budget, only_filtering in ((300, False), (3000, False), (3000, True)):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            model = runner.select_model_simulate(budget, 1, only_filtering=only_filtering)[0]
        n = int(out.getvalue().split("N=")[1].split(",")[0])
        assert n < 10000 and model in set(trace.model_id[1, :n].tolist())
        if only_filtering:  # the best-scored model of the first N steps
            assert model == trace.after(1, n, keep=1)[1][0]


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
