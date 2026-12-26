"""The NAS-Bench-101 search space (Ying et al., ICML 2019): cells of up to 7 vertices and 9 edges, with a 3x3
convolution, a 1x1 convolution or a 3x3 max-pooling on each inner vertex. About 423,000 models, on CIFAR-10.

The id of a model is its position in the hash list of the public benchmark file. Only the models whose scores
are in the benchmark data of this repository are proposed.
"""
import copy
import itertools
import json
import random
from typing import Generator

import numpy as np
from torch.utils.data import DataLoader

from src.benchmark.interface import profile_NK_trade_off
from src.benchmark.image import ImgScoreQueryApi, guess_train_one_epoch_time, guess_score_time
from src.common.constant import Config
from src.search_space.base.model_params import ModelMicroCfg, ModelMacroCfg
from src.search_space.base.space import SpaceWrapper
from src.search_space.nasbench101.model_params import NB101MacroCfg
from src.third_party.sp101_lib import nb101_api
from src.third_party.sp101_lib.model import NasBench101Network
from src.third_party.sp101_lib.nb101_api import ModelSpec

INPUT = 'input'
OUTPUT = 'output'
CONV3X3 = 'conv3x3-bn-relu'
CONV1X1 = 'conv1x1-bn-relu'
MAXPOOL3X3 = 'maxpool3x3'
NUM_VERTICES = 7
OP_SPOTS = NUM_VERTICES - 2  # the input and output vertices are fixed
ALLOWED_OPS = [CONV3X3, CONV1X1, MAXPOOL3X3]
ALLOWED_EDGES = [0, 1]  # binary adjacency matrix


class NB101MicroCfg(ModelMicroCfg):
    """One model of the space: the adjacency matrix of its cell and the operation of each vertex."""

    @classmethod
    def builder(cls, encoding: str):
        data = json.loads(encoding)
        spec = ModelSpec(data["matrix"], data["operations"])
        return NB101MicroCfg(spec)

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec

    def __str__(self):
        return json.dumps({"matrix": self.spec.original_matrix.tolist(),
                           "operations": self.spec.original_ops})


class NasBench101Space(SpaceWrapper):
    api = None  # the public benchmark file, loaded once per process

    def __init__(self, api_loc: str, modelCfg: NB101MacroCfg, loapi: ImgScoreQueryApi):
        """
        :param api_loc: the public benchmark file (nasbench_only108.pkl)
        :param modelCfg: what all models share
        :param loapi: the scores of this repository's benchmark data, to tell which models are scored
        """
        super().__init__(modelCfg, Config.NB101)
        self.api_loc = api_loc
        self.loapi = loapi

    def load(self):
        if NasBench101Space.api is None:
            NasBench101Space.api = nb101_api.NASBench(self.api_loc)

    def __len__(self):
        return len(self.api.hash_iterator())

    def _is_valid(self, new_spec: ModelSpec) -> bool:
        self.load()
        return self.api.is_valid(new_spec) and self._is_scored(new_spec)

    def _is_scored(self, new_spec: ModelSpec) -> bool:
        return self.loapi.is_arch_inside_data(self._arch_to_id(new_spec))

    def _arch_to_id(self, arch_spec: ModelSpec) -> str:
        """The id of an architecture; "-1" if the benchmark does not allow it."""
        assert isinstance(arch_spec, ModelSpec)
        self.load()
        if self.api.is_valid(arch_spec):
            arch_hash = arch_spec.hash_spec(ALLOWED_OPS)
            arch_id = list(self.api.hash_iterator()).index(arch_hash)
            return str(arch_id)
        else:
            return "-1"

    def _spec_of_id(self, arch_id) -> ModelSpec:
        arch_hash = next(itertools.islice(self.api.hash_iterator(), int(arch_id), None))
        matrix = self.api.fixed_statistics[arch_hash]['module_adjacency']
        operations = self.api.fixed_statistics[arch_hash]['module_operations']
        return ModelSpec(matrix, operations)

    # ------------------------------------------------------------------------------------ building models
    @classmethod
    def serialize_model_encoding(cls, arch_micro: ModelMicroCfg) -> str:
        assert isinstance(arch_micro, NB101MicroCfg)
        return str(arch_micro)

    @classmethod
    def deserialize_model_encoding(cls, model_encoding: str) -> ModelMicroCfg:
        return NB101MicroCfg.builder(model_encoding)

    @classmethod
    def new_arch_scratch(cls, arch_macro: ModelMacroCfg, arch_micro: ModelMicroCfg, bn: bool = True):
        assert isinstance(arch_micro, NB101MicroCfg)
        assert isinstance(arch_macro, NB101MacroCfg)
        return NasBench101Network(arch_micro.spec,
                                  arch_macro.init_channels,
                                  arch_macro.num_stacks,
                                  arch_macro.num_modules_per_stack,
                                  arch_macro.num_labels,
                                  bn)

    def new_arch_scratch_with_default_setting(self, model_encoding: str, bn: bool):
        model_micro = NasBench101Space.deserialize_model_encoding(model_encoding)
        return NasBench101Space.new_arch_scratch(self.model_cfg, model_micro, bn)

    def new_architecture(self, arch_id: str):
        self.load()
        return NasBench101Space.new_arch_scratch(self.model_cfg, NB101MicroCfg(self._spec_of_id(arch_id)), bn=True)

    # ----------------------------------------------------------------------------------------- profiling
    # The times are those measured for the paper; no model of this space is scored or trained by the system.
    def profiling(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                  cfg=None, is_simulate: bool = False) -> (float, float, int):
        return guess_score_time(self.name, dataset), guess_train_one_epoch_time(self.name, dataset), \
               profile_NK_trade_off(dataset)

    def profiling_score_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        return guess_score_time(self.name, dataset)

    def profiling_train_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        return guess_train_one_epoch_time(self.name, dataset)

    # ---------------------------------------------------------------------- for the search strategies
    def sample_all_models(self) -> Generator[str, ModelMicroCfg, None]:
        self.load()
        total_num_arch = len(self.api.hash_iterator())
        arch_id_list = random.sample(range(total_num_arch), total_num_arch)
        for arch_id in arch_id_list:
            yield str(arch_id), NB101MicroCfg(self._spec_of_id(arch_id))

    def random_architecture_id(self) -> (str, ModelMicroCfg):
        """A random cell, drawn again until it is a valid model with scores."""
        while True:
            matrix = np.random.choice(ALLOWED_EDGES, size=(NUM_VERTICES, NUM_VERTICES))
            matrix = np.triu(matrix, 1)
            ops = np.random.choice(ALLOWED_OPS, size=(NUM_VERTICES)).tolist()
            ops[0] = INPUT
            ops[-1] = OUTPUT
            spec = ModelSpec(matrix=matrix, ops=ops)
            if self._is_valid(spec):
                arch_id = self._arch_to_id(spec)
                return str(arch_id), NB101MicroCfg(spec)

    def mutate_architecture(self, parent_arch: ModelMicroCfg) -> (str, ModelMicroCfg):
        """
        The mutation of the NAS-Bench-101 paper: each edge is flipped with probability 1 / 7 and each inner
        operation is drawn again with probability 1 / 5, repeated until the result is a valid model with scores.
        """
        mutation_rate = 1.0
        assert isinstance(parent_arch, NB101MicroCfg)
        self.load()
        while True:
            new_matrix = copy.deepcopy(parent_arch.spec.original_matrix)
            new_ops = copy.deepcopy(parent_arch.spec.original_ops)

            # in expectation, one edge is flipped (most flips are pruned away)
            edge_mutation_prob = mutation_rate / NUM_VERTICES
            for src in range(0, NUM_VERTICES - 1):
                for dst in range(src + 1, NUM_VERTICES):
                    if random.random() < edge_mutation_prob:
                        new_matrix[src, dst] = 1 - new_matrix[src, dst]

            # in expectation, one operation is drawn again
            op_mutation_prob = mutation_rate / OP_SPOTS
            for ind in range(1, NUM_VERTICES - 1):
                if random.random() < op_mutation_prob:
                    available = [o for o in self.api.config['available_ops'] if o != new_ops[ind]]
                    new_ops[ind] = random.choice(available)

            new_spec = ModelSpec(new_matrix, new_ops)
            if self._is_valid(new_spec) and self._is_scored(new_spec):
                arch_id = self._arch_to_id(new_spec)
                return arch_id, NB101MicroCfg(new_spec)
