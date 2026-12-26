"""Regularized evolution, the search strategy of the filtering phase (Section 3.3 of the paper).

Paper: "Regularized Evolution for Image Classifier Architecture Search" (Real, Aggarwal, Huang and Le,
       AAAI 2019).

The strategy keeps a population of the most recently scored models.
    * While the population is not full, it proposes random models.
    * Then, each step: draw `sample_size` models from the population, take the best of them as the parent,
      mutate it into a model that was not proposed before, and propose that model. When its score arrives,
      the model joins the population and the oldest member leaves.

RegularizedEASampler gets the score of a model before it proposes the next one. AsyncRegularizedEASampler is
for several workers that score in parallel: scores come back in any order, each together with its model.
"""
import collections
import random

from src.filtering.search.base import Sampler
from src.search_space.base.model_params import ModelMicroCfg
from src.search_space.base.space import SpaceWrapper


class Model(object):
    """A member of the population."""

    def __init__(self, arch=None, score=None):
        self.arch = arch
        self.score = score

    def __str__(self):
        return "{:}".format(self.arch)


class _RegularizedEA(Sampler):
    """What the two variants share: the population and how the next model is chosen."""

    # A parent is mutated at most `max_mutate_time` times to find a model that was not proposed before, and at
    # most `max_mutate_sampler_time` parents are tried; after that the last mutation is proposed even if it
    # is a repetition.
    max_mutate_time: int
    max_mutate_sampler_time: int

    def __init__(self, space: SpaceWrapper, population_size: int, sample_size: int):
        super().__init__(space)
        self.population_size = population_size
        self.sample_size = sample_size
        self.population = collections.deque()  # the members, oldest first
        self.population_model_ids = collections.deque()  # their ids, in the same order
        self.visited = {}  # the models proposed by mutation

    def _propose(self, sorted_model_ids: list) -> (str, ModelMicroCfg):
        """
        :param sorted_model_ids: the ids of the scored models, from the lowest score to the highest
        :return: the id and the architecture of the next model to score
        """
        # the population is not full yet: a random model that is not in it
        if len(self.population) < self.population_size:
            while True:
                arch_id, arch_micro = self.space.random_architecture_id()
                if str(arch_id) not in self.population_model_ids:
                    break
            return arch_id, arch_micro

        # the population is full: mutate the best of a random sample
        cur_mutate_sampler_time = 0
        is_found_new = False
        while cur_mutate_sampler_time < self.max_mutate_sampler_time:
            cur_mutate_time = 0

            sample = []
            sample_ids = []
            while len(sample) < self.sample_size:
                candidate = random.choice(list(self.population))
                candidate_id = self.population_model_ids[self.population.index(candidate)]
                sample.append(candidate)
                sample_ids.append(candidate_id)

            # the parent is the member of the sample that ranks highest among the scored models
            parent_id = max(sample_ids, key=lambda _id: sorted_model_ids.index(str(_id)))
            parent = sample[sample_ids.index(parent_id)]

            while cur_mutate_time < self.max_mutate_time:
                arch_id, arch_micro = self.space.mutate_architecture(parent.arch)
                # a new model, or every model of the space has been proposed already
                if arch_id not in self.visited or len(self.space) == len(self.visited):
                    self.visited[arch_id] = True
                    is_found_new = True
                    break
                cur_mutate_time += 1

            if is_found_new:
                break
            cur_mutate_sampler_time += 1

        return arch_id, arch_micro

    def _add_to_population(self, arch_id, arch_micro: ModelMicroCfg, score: float) -> None:
        """The scored model joins the population; once the population is full, the oldest member leaves."""
        was_full = len(self.population) >= self.population_size
        self.population.append(Model(arch_micro, score))
        self.population_model_ids.append(arch_id)
        if was_full:
            self.population.popleft()
            self.population_model_ids.popleft()


class RegularizedEASampler(_RegularizedEA):
    """One model at a time: fit_sampler(score) is called before the next sample_next_arch."""

    max_mutate_time = 4
    max_mutate_sampler_time = 4

    def __init__(self, space: SpaceWrapper, population_size: int, sample_size: int):
        super().__init__(space, population_size, sample_size)
        # the model proposed last, which the next score belongs to
        self.current_arch_id = None
        self.current_arch_micro = None

    def sample_next_arch(self, sorted_model_ids: list) -> (str, ModelMicroCfg):
        self.current_arch_id, self.current_arch_micro = self._propose(sorted_model_ids)
        return self.current_arch_id, self.current_arch_micro

    def fit_sampler(self, score: float):
        self._add_to_population(self.current_arch_id, self.current_arch_micro, score)


class AsyncRegularizedEASampler(_RegularizedEA):
    """Several models are being scored at once: each score comes back with its model (async_fit_sampler)."""

    max_mutate_time = 2
    max_mutate_sampler_time = 3

    def sample_next_arch(self, sorted_model_ids: list) -> (str, ModelMicroCfg):
        return self._propose(sorted_model_ids)

    def fit_sampler(self, score: float):
        raise NotImplementedError("the score must come with its model: use async_fit_sampler")

    def async_fit_sampler(self, current_arch_id, current_arch_micro: ModelMicroCfg, score: float):
        self._add_to_population(current_arch_id, current_arch_micro, score)
