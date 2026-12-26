"""Uniform allocation, a refinement algorithm that TRAILS is compared with (Figures 7 and 13)."""
from copy import copy

from src.common.constant import Config
from src.refinement.base import RefinementAlgorithm


class UniformAllocation(RefinementAlgorithm):
    """
    Every candidate is trained for the same U epochs (at most `cfg.refinement.epoch`), and the one with the best
    performance wins. With U = `cfg.refinement.epoch` this is the full training of every candidate.

    The performance returned for the winner is the one after `cfg.refinement.epoch` epochs; when the winner was
    trained for fewer epochs, the rest of its training is not added to the cost.
    Training results are always looked up in the benchmark.
    """
    name = Config.UNIFORM

    @staticmethod
    def pre_calculate_epoch_required(K: int, U: int, eta: int = 3, max_unit_per_model: int = 200) -> int:
        return K * U

    def run_refinement(self, U: int, candidates_m: list) -> (str, float, int, float):
        candidates = copy(candidates_m)
        min_budget_required = 0

        if U >= self.max_unit_per_model:
            U = self.max_unit_per_model

        total_time = 0
        total_score = []
        for cand in candidates:
            score, time_usage = self._evaluator.evaluate(cand, U)
            total_time += time_usage
            total_score.append((cand, score))
            min_budget_required += U
        scored_cand = sorted(total_score, key=lambda x: x[1])  # from the worst to the best
        candidate = scored_cand[-1][0]
        best_perform, _ = self._evaluator.evaluate(candidate, self.max_unit_per_model)
        return candidate, best_perform, min_budget_required, total_time
