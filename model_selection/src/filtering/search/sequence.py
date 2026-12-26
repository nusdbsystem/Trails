"""Every model of the search space, one after the other."""
from src.filtering.search.base import Sampler
from src.search_space.base.model_params import ModelMicroCfg
from src.search_space.base.space import SpaceWrapper


class SequenceSampler(Sampler):

    def __init__(self, space: SpaceWrapper):
        super().__init__(space)
        self.arch_gene = self.space.sample_all_models()

    def sample_next_arch(self, sorted_model: list = None) -> (str, ModelMicroCfg):
        """
        :return: the next model in the order of space.sample_all_models(); (None, None) after the last one
        """
        try:
            return next(self.arch_gene)
        except StopIteration:
            return None, None

    def fit_sampler(self, score: float):
        pass  # the order does not depend on the scores
