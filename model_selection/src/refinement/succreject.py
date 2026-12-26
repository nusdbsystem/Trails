"""Successive rejects, a refinement algorithm that TRAILS is compared with (Figures 7 and 13).

Paper: "Best Arm Identification in Multi-Armed Bandits" (Audibert, Bubeck and Munos, COLT 2010).
"""
from copy import copy

from src.common.constant import Config
from src.refinement.base import RefinementAlgorithm


class SuccessiveRejects(RefinementAlgorithm):
    """
    Each round removes the one candidate with the lowest performance. With c candidates left, each of them is
    trained for K * U / c epochs (rounded down), where K is the number of candidates at the start: U epochs in
    the first round, more as candidates are removed. This is the schedule of the original algorithm, whose
    number of pulls per arm is proportional to 1 / (number of arms left).
    A round whose number of epochs is the same as in the round before trains nothing and removes the next
    worst candidate by the results it already has. When the epochs of a round reach `cfg.refinement.epoch`, the
    candidates still left are trained for `cfg.refinement.epoch` epochs and the best one wins.

    The performance returned for the winner is the one after `cfg.refinement.epoch` epochs; when the winner was
    trained for fewer epochs, the rest of its training is not added to the cost.
    In the original algorithm the pulls of a round are added to those of the rounds before. Here a round
    trains from the start, as in the two other algorithms, so that it costs more than in the original.
    Training results are always looked up in the benchmark.
    """
    name = Config.SUCCREJCT

    @staticmethod
    def pre_calculate_epoch_required(K: int, U: int, eta: int = 3, max_unit_per_model: int = 200) -> int:
        total_epoch_each_rounds = K * U
        min_budget_required = 0

        previous_epoch = None
        while True:
            cur_cand_num = K
            if cur_cand_num == 1:
                break
            epoch_per_model = int(total_epoch_each_rounds / cur_cand_num)
            if previous_epoch is None:
                previous_epoch = epoch_per_model
            elif previous_epoch == epoch_per_model:
                # the same epochs as in the round before: nothing is trained, one candidate is removed
                K = cur_cand_num - 1
                continue

            previous_epoch = epoch_per_model

            if epoch_per_model >= max_unit_per_model:
                epoch_per_model = max_unit_per_model

            min_budget_required += epoch_per_model * cur_cand_num
            if epoch_per_model == max_unit_per_model:
                K = 1  # every candidate is fully trained: the best one wins
            else:
                K = cur_cand_num - 1  # the worst one is removed
        return min_budget_required

    def run_refinement(self, U: int, candidates_m: list) -> (str, float, int, float):
        total_time = 0
        candidates = copy(candidates_m)
        total_epoch_each_rounds = len(candidates) * U
        min_budget_required = 0
        previous_epoch = None
        scored_cand = None  # (candidate, performance) of the last round that trained, from the worst to the best
        while True:
            cur_cand_num = len(candidates)
            if cur_cand_num == 1:
                break
            total_score = []
            epoch_per_model = int(total_epoch_each_rounds / cur_cand_num)

            if previous_epoch is None:
                previous_epoch = epoch_per_model
            elif previous_epoch == epoch_per_model:
                # the same epochs as in the round before: nothing is trained, the next worst one is removed
                num_keep = cur_cand_num - 1
                candidates = [ele[0] for ele in scored_cand[-num_keep:]]
                continue

            previous_epoch = epoch_per_model

            if epoch_per_model >= self.max_unit_per_model:
                epoch_per_model = self.max_unit_per_model

            for cand in candidates:
                score, time_usage = self._evaluator.evaluate(cand, epoch_per_model)
                total_time += time_usage
                total_score.append((cand, score))
                min_budget_required += epoch_per_model
            scored_cand = sorted(total_score, key=lambda x: x[1])

            if epoch_per_model == self.max_unit_per_model:
                candidates = [scored_cand[-1][0]]  # every candidate is fully trained: the best one wins
            else:
                num_keep = cur_cand_num - 1  # the worst one is removed
                candidates = [ele[0] for ele in scored_cand[-num_keep:]]

        best_perform, _ = self._evaluator.evaluate(candidates[0], self.max_unit_per_model)
        return candidates[0], best_perform, min_budget_required, total_time
