"""
Checks of the three refinement algorithms (SUCCHALF, SUCCREJCT, UNIFORM) against their published definitions,
and of the rule that a lookup takes the number of trained epochs.

    python model_selection/tests/test_refinement.py            (or: python -m pytest <this file>)

The algorithm checks need no data: the training of a model is replaced by a made-up table of learning curves.
The lookup checks read the benchmark tables and are skipped when `base_dir` does not point at exp_data.
"""
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("log_logger_folder_name", tempfile.mkdtemp(prefix="trails_test_log_"))  # the system logs on import

from src.refinement.succhalf import SuccessiveHalving
from src.refinement.succreject import SuccessiveRejects
from src.refinement.uniform import UniformAllocation


class Curves:
    """Stands in for training: model i after e epochs has performance table[i, e - 1] and has cost e seconds."""

    def __init__(self, models: int, epochs: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        quality = rng.uniform(0.5, 1.0, size=(models, 1))
        e = np.arange(1, epochs + 1)[None, :]
        # rising curves with noise, so that the order of the models changes from epoch to epoch
        self.table = quality * (1 - np.exp(-e / 5)) + rng.normal(0, 0.02, size=(models, epochs))
        self.calls = []  # (model, epochs), in the order asked

    def evaluate(self, cand, epochs):
        assert epochs >= 1 and epochs == int(epochs), f"asked for {epochs} epochs"
        self.calls.append((cand, epochs))
        return float(self.table[int(cand), epochs - 1]), float(epochs)

    def rounds(self, last_is_report=True):
        """The calls grouped into rounds of equal epochs: [(models, epochs)]. The last call reports the winner."""
        calls = self.calls[:-1] if last_is_report else self.calls
        out = []
        for cand, e in calls:
            if out and out[-1][1] == e and cand not in out[-1][0]:
                out[-1][0].append(cand)
            else:
                out.append(([cand], e))
        return out


def make(cls, curves, most_epochs, eta=3):
    alg = cls(search_space_ins=None, dataset_name="made_up", eta=eta, time_per_epoch=1.0,
              cfg=SimpleNamespace(refinement=SimpleNamespace(epoch=most_epochs)))
    alg._evaluator = curves
    return alg


def best(curves, models, epochs, keep):
    order = sorted(models, key=lambda m: curves.table[int(m), epochs - 1], reverse=True)
    return order[:keep]


# ---------------------------------------------------------------- successive halving
def test_sh_is_the_hyperband_bracket():
    """Li et al., Hyperband (JMLR 2018), Table 1, bracket s = 4 with eta = 3 and R = 81:
    81 models for 1 epoch, 27 for 3, 9 for 9, 3 for 27, and one model is left."""
    curves = Curves(81, 81)
    alg = make(SuccessiveHalving, curves, most_epochs=81)
    models = [str(i) for i in range(81)]
    winner, performance, epochs_used, seconds = alg.run_refinement(1, models)

    rounds = curves.rounds()
    assert [(len(m), e) for m, e in rounds] == [(81, 1), (27, 3), (9, 9), (3, 27)]
    # each round keeps the best third of the round before, judged at that round's epochs
    for (now, e), (after, _) in zip(rounds, rounds[1:]):
        assert sorted(after) == sorted(best(curves, now, e, len(now) // 3))
    assert winner == best(curves, rounds[-1][0], 27, 1)[0]
    # the paper's T2 = K * U * floor(log_eta K), in epochs: 81 * 1 * 4
    assert epochs_used == 81 * 1 * 4 == seconds
    # reported: the winner after the most epochs
    assert performance == curves.table[int(winner), 80]


def test_sh_stops_at_the_most_epochs():
    """With at most 14 epochs: 100 models for 1 epoch, 33 for 3, 11 for 9, and the 3 left for 14."""
    curves = Curves(100, 14)
    alg = make(SuccessiveHalving, curves, most_epochs=14)
    winner, performance, epochs_used, seconds = alg.run_refinement(1, [str(i) for i in range(100)])
    rounds = curves.rounds()
    assert [(len(m), e) for m, e in rounds] == [(100, 1), (33, 3), (11, 9), (3, 14)]
    assert winner == best(curves, rounds[-1][0], 14, 1)[0]
    assert epochs_used == 100 * 1 + 33 * 3 + 11 * 9 + 3 * 14 == seconds
    assert performance == curves.table[int(winner), 13]


def test_sh_cost_is_the_planned_cost():
    for K in (2, 3, 5, 10, 27, 40, 100, 200):
        for U in (1, 2, 3, 7, 14, 30):
            for R in (1, 10, 14, 200):
                curves = Curves(K, R)
                alg = make(SuccessiveHalving, curves, most_epochs=R)
                _, _, epochs_used, seconds = alg.run_refinement(U, [str(i) for i in range(K)])
                plan = SuccessiveHalving.pre_calculate_epoch_required(K, U, 3, R)
                spent = sum(len(m) * e for m, e in curves.rounds())
                assert epochs_used == plan == spent == seconds, (K, U, R, epochs_used, plan, spent)


# ---------------------------------------------------------------- successive rejects
def test_sr_follows_audibert_and_bubeck():
    """Audibert and Bubeck (COLT 2010): in phase k = 1 .. K-1 every arm still in is pulled until it has
    n_k = ceil((n - K) / (logbar(K) * (K + 1 - k))) pulls, with logbar(K) = 1/2 + sum_{i=2..K} 1/i, and the
    worst arm is dismissed. The code takes K * U / (arms left), rounded down: the same schedule for the budget
    n that makes n_1 = U, up to the rounding."""
    K, U = 100, 1
    curves = Curves(K, 100)
    alg = make(SuccessiveRejects, curves, most_epochs=100)
    models = [str(i) for i in range(K)]
    winner, performance, epochs_used, seconds = alg.run_refinement(U, models)

    logbar = 0.5 + sum(1 / i for i in range(2, K + 1))
    n = K + K * U * logbar
    n_k = {K + 1 - k: math.ceil((n - K) / (logbar * (K + 1 - k))) for k in range(1, K)}  # by number of arms left

    left = list(models)
    for now, e in curves.rounds():
        # between two rounds that train, arms were dismissed one at a time by the results of the earlier round
        assert set(now) <= set(left)
        assert e == min(K * U // len(now), 100)
        assert abs(e - n_k[len(now)]) <= 1, (len(now), e, n_k[len(now)])
        left = now
    # dismissals: replay them from the definition
    left, results = list(models), {}
    for c in range(K, 1, -1):
        e = min(K * U // c, 100)
        if results.get("epochs") != e:
            results = {"epochs": e, "of": {m: curves.table[int(m), e - 1] for m in left}}
        if e == 100:
            left = [max(left, key=lambda m: results["of"][m])]
            break
        left.remove(min(left, key=lambda m: results["of"][m]))
    assert winner == left[0]
    assert performance == curves.table[int(winner), 99]


def test_sr_cost_is_the_planned_cost():
    for K in (2, 3, 5, 10, 27, 40, 100):
        for U in (1, 2, 3, 7, 14):
            for R in (1, 10, 14, 200):
                curves = Curves(K, R)
                alg = make(SuccessiveRejects, curves, most_epochs=R)
                _, _, epochs_used, seconds = alg.run_refinement(U, [str(i) for i in range(K)])
                plan = SuccessiveRejects.pre_calculate_epoch_required(K, U, 3, R)
                spent = sum(len(m) * e for m, e in curves.rounds())
                assert epochs_used == plan == spent == seconds, (K, U, R, epochs_used, plan, spent)


# ---------------------------------------------------------------- uniform allocation
def test_uniform_trains_every_model_equally():
    curves = Curves(50, 14)
    alg = make(UniformAllocation, curves, most_epochs=14)
    models = [str(i) for i in range(50)]
    for U, trained in ((1, 1), (5, 5), (14, 14), (30, 14)):  # more than 14 epochs is cut to 14
        curves.calls.clear()
        winner, performance, epochs_used, seconds = alg.run_refinement(U, models)
        assert [(len(m), e) for m, e in curves.rounds()] == [(50, trained)]
        assert winner == best(curves, models, trained, 1)[0]
        assert epochs_used == 50 * trained == seconds
        assert performance == curves.table[int(winner), 13]


# ---------------------------------------------------------------- lookups count epochs
def _has_data():
    base = os.environ.get("base_dir")
    return bool(base) and os.path.isdir(os.path.join(base, "benchmark", "trained"))


def test_lookup_takes_the_number_of_epochs():
    if not _has_data():
        print("   (skipped: base_dir does not point at exp_data)")
        return
    from src.benchmark.interface import SimulateTrain
    from src.benchmark.store import TrainedTable
    for space, dataset, field, most in (("mlp_sp", "frappe", "valid_auc", 14), ("mlp_sp", "criteo", "valid_auc", 10),
                                        ("mlp_sp", "uci_diabetes", "valid_auc", 1),
                                        ("nasbench201", "cifar10", "test_accuracy", 200),
                                        ("nasbench201", "cifar100", "test_accuracy", 200),
                                        ("nasbench201", "ImageNet16-120", "test_accuracy", 200)):
        table, lookup = TrainedTable.load(space, dataset), SimulateTrain(space)
        for model in list(table.model_ids)[:50]:
            row = table.row[model]
            at = lambda epochs: (float(table[field][row, epochs - 1]), float(table["time"][row, epochs - 1]))
            assert lookup.get_ground_truth(model, dataset, 1) == at(1)                  # 1 = after the first epoch
            assert lookup.get_ground_truth(model, dataset, most) == at(most)
            assert lookup.get_ground_truth(model, dataset, None) == at(most)            # None = fully trained
            assert lookup.get_ground_truth(model, dataset, most + 5) == at(most)        # never beyond the most
            if most >= 3:
                assert lookup.get_ground_truth(model, dataset, 3) == at(3)
            try:
                lookup.get_ground_truth(model, dataset, 0)
                raise AssertionError("0 epochs must be refused")
            except KeyError:
                pass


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
