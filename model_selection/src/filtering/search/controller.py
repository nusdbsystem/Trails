"""The controller of the filtering phase: it drives a search strategy and keeps the ranking of the scored
models.

    controller = SampleController(RegularizedEASampler(space, population_size=10, sample_size=3))
    arch_id, arch = controller.sample_next_arch()          # which model to score next
    controller.fit_sampler(arch_id, {"jacflow": score})    # its score
    controller.get_current_top_k_models(k)                 # the k best models so far, the best one last
"""
import bisect

from src.filtering.search.base import Sampler
from src.search_space.base.model_params import ModelMicroCfg


class RankedModels(list):
    """
    The ids of the scored models, from the lowest score to the highest; of two models with the same score,
    the one scored later comes later. It is a plain list with one difference: index(model_id) finds the
    position by bisection instead of scanning the list. The search strategy asks for the position of a few
    models at every step, and scanning made a search of N models cost N * N steps.
    """

    def __init__(self):
        super().__init__()
        self._keys = []  # (score, order of arrival) of the model at each position; ascending, like the list
        self._key_of = {}  # model id -> its (score, order of arrival)

    def add(self, model_id, score: float) -> None:
        """Put a newly scored model after all models with a score <= `score`."""
        position = bisect.bisect_right(self._keys, (score, float("inf")))
        key = (score, len(self._key_of))
        self._key_of[model_id] = key
        self._keys.insert(position, key)
        self.insert(position, model_id)

    def index(self, model_id, *bounds):
        if bounds or model_id not in self._key_of:
            return super().index(model_id, *bounds)
        return bisect.bisect_left(self._keys, self._key_of[model_id])


class SampleController(object):

    def __init__(self, search_strategy: Sampler):
        self.search_strategy = search_strategy
        # The scored models, the best one last. The search strategy can come back to a model it has scored
        # before; such a model keeps its place and is not added a second time, so that the K best models
        # handed to the refinement phase are K different models.
        self.ranked_models = RankedModels()

    def sample_next_arch(self) -> (str, ModelMicroCfg):
        """
        :return: the id and the architecture of the next model to score
        """
        return self.search_strategy.sample_next_arch(self.ranked_models)

    def fit_sampler(self, arch_id: str, alg_score: dict, is_sync: bool = True, arch_micro=None) -> float:
        """
        Take the score of a model: rank the model and tell the search strategy.
        :param arch_id: the id of the model
        :param alg_score: {metric: score}; with several metrics the scores are added
        :param is_sync: True if the strategy got this model from its last sample_next_arch;
                        False if models are scored in parallel, then `arch_micro` is needed
        :param arch_micro: the architecture of the model, for is_sync = False
        :return: the score the model is ranked by
        """
        score = 0
        for alg in alg_score:
            score += float(alg_score[alg])
        if arch_id not in self.ranked_models._key_of:
            self.ranked_models.add(arch_id, score)

        if is_sync:
            self.search_strategy.fit_sampler(score)
        else:
            self.search_strategy.async_fit_sampler(arch_id, arch_micro, score)
        return score

    def get_current_top_k_models(self, k: int = -1) -> list:
        """
        :param k: how many models; -1 for all of them
        :return: the ids of the k best models so far, from the lowest score to the highest
        """
        if k == -1:
            return self.ranked_models
        return self.ranked_models[-k:]
