"""The interface of a search strategy."""
from abc import ABC, abstractmethod

from src.search_space.base.model_params import ModelMicroCfg
from src.search_space.base.space import SpaceWrapper


class Sampler(ABC):

    def __init__(self, space: SpaceWrapper):
        self.space = space

    @abstractmethod
    def sample_next_arch(self, sorted_model: list) -> (str, ModelMicroCfg):
        """
        Propose the next model to score.
        :param sorted_model: the ids of the models scored so far, from the lowest score to the highest
        :return: the id of the model and its architecture
        """
        raise NotImplementedError

    @abstractmethod
    def fit_sampler(self, score: float):
        """
        Take the score of the model that sample_next_arch returned last.
        :param score: the score; the higher the better
        """
        raise NotImplementedError
