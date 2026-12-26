"""The interface of a search space.

A search space knows its models: how to name them, build them, enumerate them, draw and mutate them, and how
long scoring and training one of them takes. The rest of the system works with any search space through this
interface (init_search_space.py builds the one a configuration names).

Three names for a model appear in the interface:
    arch id          a short text that identifies the model within the space
    ModelMicroCfg    the architecture as an object
    model encoding   the architecture as text (serialize_model_encoding), enough to build the model elsewhere
"""
from abc import ABC, abstractmethod
from typing import Generator

from torch.utils.data import DataLoader

from src.search_space.base.model_params import ModelMacroCfg, ModelMicroCfg


class SpaceWrapper(ABC):

    def __init__(self, cfg: ModelMacroCfg, name: str):
        """
        :param cfg: what all models of the space share (number of labels, channels, ...)
        :param name: Config.MLPSP, Config.NB101 or Config.NB201
        """
        self.model_cfg = cfg
        self.name = name

    @abstractmethod
    def load(self):
        """Load what the space needs from disk (the list of models of a benchmark). Called once."""
        raise NotImplementedError

    @abstractmethod
    def __len__(self):
        """How many models the space has."""
        raise NotImplementedError

    # ------------------------------------------------------------------------------------ building models
    @classmethod
    @abstractmethod
    def serialize_model_encoding(cls, arch_micro: ModelMicroCfg) -> str:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def deserialize_model_encoding(cls, model_encoding: str) -> ModelMicroCfg:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def new_arch_scratch(cls, arch_macro: ModelMacroCfg, arch_micro: ModelMicroCfg, bn: bool = True):
        """
        Build a model with fresh weights.
        :param arch_macro: what all models of the space share
        :param arch_micro: the architecture
        :param bn: with batch normalization or without
        """
        raise NotImplementedError

    @abstractmethod
    def new_arch_scratch_with_default_setting(self, model_encoding: str, bn: bool):
        """Build a model with fresh weights from its encoding, for scoring."""
        raise NotImplementedError

    @abstractmethod
    def new_architecture(self, arch_id: str):
        """Build a model with fresh weights from its id, for training."""
        raise NotImplementedError

    # ----------------------------------------------------------------------------------------- profiling
    @abstractmethod
    def profiling(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                  cfg=None, is_simulate: bool = False) -> (float, float, int):
        """
        What the coordinator needs to plan a time budget.
        :param dataset: name of the dataset
        :param train_loader, val_loader: the data, when times are measured (is_simulate = False)
        :param cfg: the parameters (TrailsConfig)
        :param is_simulate: look the times up instead of measuring them
        :return: seconds to score one model, seconds to train one model for one epoch, the ratio N/K
        """
        raise NotImplementedError

    @abstractmethod
    def profiling_score_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        """The first value of profiling alone: seconds to score one model."""
        raise NotImplementedError

    @abstractmethod
    def profiling_train_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        """The second value of profiling alone: seconds to train one model for one epoch."""
        raise NotImplementedError

    # ---------------------------------------------------------------------- for the search strategies
    @abstractmethod
    def sample_all_models(self) -> Generator[str, ModelMicroCfg, None]:
        """Every model of the space, in a random order: (arch id, architecture)."""
        raise NotImplementedError

    @abstractmethod
    def random_architecture_id(self) -> (str, ModelMicroCfg):
        """A random model of the space: (arch id, architecture)."""
        raise NotImplementedError

    @abstractmethod
    def mutate_architecture(self, parent_arch: ModelMicroCfg) -> (str, ModelMicroCfg):
        """A model one mutation away from the parent: (arch id, architecture). For regularized evolution."""
        raise NotImplementedError
