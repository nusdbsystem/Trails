"""Random models of the search space, each one at most once."""
from src.filtering.search.base import Sampler
from src.search_space.base.model_params import ModelMicroCfg
from src.search_space.base.space import SpaceWrapper


class RandomSampler(Sampler):

    def __init__(self, space: SpaceWrapper):
        super().__init__(space)
        self.visited = []

    def sample_next_arch(self, sorted_model: list = None) -> (str, ModelMicroCfg):
        while True:
            arch_id, model_micro = self.space.random_architecture_id()
            if arch_id not in self.visited:
                self.visited.append(arch_id)
                return str(arch_id), model_micro

    def fit_sampler(self, score: float):
        pass  # the draws do not depend on the scores
