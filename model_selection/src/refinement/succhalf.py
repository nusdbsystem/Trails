"""Successive halving, the refinement algorithm of TRAILS (Section 3.4 of the paper).

Paper: "Non-stochastic Best Arm Identification and Hyperparameter Optimization" (Jamieson and Talwalkar,
       AISTATS 2016); the schedule with a reduction factor eta is that of one bracket of Hyperband
       (Li et al., JMLR 2018).
"""
from src.common.constant import Config
from src.logger import logger
from src.refinement.base import RefinementAlgorithm


class SuccessiveHalving(RefinementAlgorithm):
    """
    The first round trains each of the K candidates for U epochs and keeps the best K/eta of them (rounded down).
    Each later round trains the kept candidates for eta times more epochs and again keeps the best 1/eta.
    It stops when one candidate is left. If the epochs of a round reach `cfg.refinement.epoch` first, that round
    trains the candidates still left for `cfg.refinement.epoch` epochs and the best one wins.

    The performance returned for the winner is the one after `cfg.refinement.epoch` epochs; when the winner was
    trained for fewer epochs, the rest of its training is not added to the cost. That holds when the benchmark is
    looked up (is_simulate). When the models are really trained, the winner is not trained further, and the
    performance returned is the one it reached in its last round.
    """
    name = Config.SUCCHALF

    @staticmethod
    def pre_calculate_epoch_required(K: int, U: int, eta: int = 3, max_unit_per_model: int = 200) -> int:
        if K == 1:
            return 0

        cur_cand_num = K
        cur_epoch = min(U, max_unit_per_model)
        total_epochs = 0

        while cur_cand_num > 1 and cur_epoch < max_unit_per_model:
            total_epochs += cur_cand_num * cur_epoch
            cur_cand_num = int(cur_cand_num * (1 / eta))  # keep 1/eta of the candidates
            cur_epoch = min(cur_epoch * eta, max_unit_per_model)  # and train them eta times longer

        # the epochs reached the most a model is trained for while several candidates are left: one last round
        if cur_cand_num > 1 and cur_epoch >= max_unit_per_model:
            total_epochs += cur_cand_num * max_unit_per_model

        return total_epochs

    def run_refinement(self, U: int, candidates_m: list) -> (str, float, int, float):
        total_time = 0
        if len(candidates_m) == 0:
            raise ValueError("No model to explore during the second phase!")
        if len(candidates_m) == 1:
            # nothing to select: report the model's performance after all epochs
            best_perform, _ = self._evaluator.evaluate(candidates_m[0], self.max_unit_per_model)
            return candidates_m[0], best_perform, 0, 0

        eta = self.eta
        max_unit_per_model = self.max_unit_per_model

        cur_cand_num = len(candidates_m)
        cur_epoch = min(U, max_unit_per_model)
        total_epochs = 0

        while cur_cand_num > 1 and cur_epoch < max_unit_per_model:
            logger.info(f"4. [trails] Refinement phase: train {len(candidates_m)} models for {cur_epoch} epoch(s) each")
            scores = []
            for cand in candidates_m:
                score, time_usage = self._evaluator.evaluate(cand, cur_epoch)
                scores.append((score, cand))
                total_epochs += cur_epoch
                total_time += time_usage

            # keep the best 1/eta, at least one model
            scores.sort(reverse=True, key=lambda x: x[0])
            cur_cand_num = max(int(cur_cand_num * (1 / eta)), 1)
            candidates_m = [x[1] for x in scores[:cur_cand_num]]

            cur_epoch = min(cur_epoch * eta, max_unit_per_model)

        # the epochs reached the most a model is trained for while several candidates are left: one last round
        if cur_cand_num > 1 and cur_epoch >= max_unit_per_model:
            logger.info(
                f"4. [trails] Refinement phase: train {len(candidates_m)} models for {max_unit_per_model} epoch(s) each")
            scores = []
            for cand in candidates_m:
                score, time_usage = self._evaluator.evaluate(cand, max_unit_per_model)
                scores.append((score, cand))
                total_epochs += cur_epoch
                total_time += time_usage
            scores.sort(reverse=True, key=lambda x: x[0])
            candidates_m = [scores[0][1]]

        # The performance of the selected model. When the benchmark is looked up: after all epochs.
        # When the models are really trained: what it reached in the last round, the result it was selected by
        # (it is not trained further here).
        if self.is_simulate:
            logger.info(f"4. [trails] Refinement phase: selected {candidates_m[0]}; "
                        f"its performance after all epochs is looked up")
            best_perform, _ = self._evaluator.evaluate(candidates_m[0], self.max_unit_per_model)
        else:
            best_perform = scores[0][0]
            logger.info(f"4. [trails] Refinement phase: selected {candidates_m[0]}, "
                        f"validation AUC in its last round {best_perform:.4f}")
        return candidates_m[0], best_perform, total_epochs, total_time
