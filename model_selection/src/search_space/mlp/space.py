"""The MLP search space for tabular data (Section 6.1 of the paper): multi-layer perceptrons with a fixed
number of hidden layers, each layer taking one of `layer_choices` sizes.

A model is named by its layer sizes, e.g. "128-64-32-16"; this name is both its id and its encoding.
"""
import copy
import itertools
import random
import time
from copy import deepcopy
from typing import Generator

import torch
from torch.utils.data import DataLoader

from src.benchmark.interface import profile_NK_trade_off
from src.benchmark.tabular import GTMLP
from src.common.constant import Config, CommonVars
from src.filtering.metrics import METRICS
from src.logger import logger
from src.refinement.trainer import ModelTrainer
from src.search_space.base.model_params import ModelMicroCfg, ModelMacroCfg
from src.search_space.base.space import SpaceWrapper
from src.search_space.mlp.model import DNNModel
from src.search_space.mlp.model_params import MlpMacroCfg

# the sizes a hidden layer can take: 20 sizes (Frappe, Diabetes: 20^4 = 160,000 models) or 10 (Criteo: 10,000)
DEFAULT_LAYER_CHOICES_20 = [8, 16, 24, 32,
                            48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256,
                            384, 512]
DEFAULT_LAYER_CHOICES_10 = [8, 16, 32,
                            48, 96, 112, 144, 176, 240,
                            384]


class MlpMicroCfg(ModelMicroCfg):
    """One model of the space: the sizes of its hidden layers."""

    @classmethod
    def builder(cls, encoding: str):
        return MlpMicroCfg([int(ele) for ele in encoding.split("-")])

    def __init__(self, hidden_layer_list: list):
        super().__init__()
        self.hidden_layer_list = hidden_layer_list

    def __str__(self):
        return "-".join(str(x) for x in self.hidden_layer_list)


class MlpSpace(SpaceWrapper):

    def __init__(self, modelCfg: MlpMacroCfg):
        super().__init__(modelCfg, Config.MLPSP)

    def load(self):
        pass  # nothing to load: the models are built from their names

    def __len__(self):
        return len(self.model_cfg.layer_choices) ** self.model_cfg.num_layers

    # ------------------------------------------------------------------------------------ building models
    @classmethod
    def serialize_model_encoding(cls, arch_micro: ModelMicroCfg) -> str:
        assert isinstance(arch_micro, MlpMicroCfg)
        return str(arch_micro)

    @classmethod
    def deserialize_model_encoding(cls, model_encoding: str) -> ModelMicroCfg:
        return MlpMicroCfg.builder(model_encoding)

    @classmethod
    def new_arch_scratch(cls, arch_macro: ModelMacroCfg, arch_micro: ModelMicroCfg, bn: bool = True,
                         init_method: str = 'he') -> DNNModel:
        assert isinstance(arch_micro, MlpMicroCfg)
        assert isinstance(arch_macro, MlpMacroCfg)
        return DNNModel(
            nfield=arch_macro.nfield,
            nfeat=arch_macro.nfeat,
            nemb=arch_macro.nemb,
            hidden_layer_list=arch_micro.hidden_layer_list,
            dropout_rate=0,
            noutput=arch_macro.num_labels,
            use_bn=bn,
            init_method=init_method)

    def new_arch_scratch_with_default_setting(self, model_encoding: str, bn: bool,
                                              init_method: str = 'he') -> DNNModel:
        """
        :param init_method: 'he', 'xavier' or 'lecun', how the weights of the linear layers are initialized
        """
        return MlpSpace.new_arch_scratch(
            self.model_cfg, MlpSpace.deserialize_model_encoding(model_encoding), bn, init_method)

    def new_architecture(self, arch_id: str) -> DNNModel:
        """The model to train: with batch normalization and He initialization."""
        return self.new_arch_scratch_with_default_setting(arch_id, bn=True)

    def _largest_model(self, cfg, use_bn: bool = True) -> DNNModel:
        """The largest model of the space; profiling measures the time on it."""
        return DNNModel(
            nfield=cfg.data.nfield,
            nfeat=cfg.data.nfeat,
            nemb=cfg.space.nemb,
            hidden_layer_list=[DEFAULT_LAYER_CHOICES_20[-1]] * self.model_cfg.num_layers,
            dropout_rate=0,
            noutput=self.model_cfg.num_labels,
            use_bn=use_bn)

    # ----------------------------------------------------------------------------------------- profiling
    def _score_time(self, dataset: str, train_loader: DataLoader, cfg, is_simulate: bool, device: str) -> float:
        """
        Seconds to score one model with JacFlow (NASWOT and SynFlow).
        Simulated: the time measured for the paper (GTMLP). Otherwise: measured now, on the largest model.
        """
        if is_simulate:
            return GTMLP(dataset).get_score_one_model_time("cpu")

        batch = iter(train_loader).__next__()
        target = batch['y'].type(torch.LongTensor)
        batch['id'] = batch['id'].to(device)
        batch['value'] = batch['value'].to(device)
        target = target.to(device)

        # NASWOT, on a model with batch normalization and the batch of data
        super_net = self._largest_model(cfg)
        super_net.init_embedding(requires_grad=False)
        super_net.to(device)
        begin = time.time()  # from here on, as the first profiling of the system did
        METRICS[CommonVars.NAS_WOT].score_timed(
            arch=super_net, device=device, space_name=self.name, batch_data=batch, batch_labels=target)
        del super_net

        # SynFlow, on a model without batch normalization and an all-ones input
        super_net = self._largest_model(cfg, use_bn=False)
        super_net.init_embedding(requires_grad=False)
        super_net.to(device)
        all_ones = super_net.generate_all_ones_embedding(4).float().to(device)
        METRICS[CommonVars.PRUNE_SYNFLOW].score_timed(
            arch=super_net, device=device, space_name=self.name, batch_data=all_ones, batch_labels=target)
        del super_net

        return time.time() - begin

    def _train_time(self, dataset: str, train_loader: DataLoader, val_loader: DataLoader, cfg,
                    is_simulate: bool, lookup_device: str) -> float:
        """
        Seconds to train one model for one epoch.
        Simulated: the time measured for the paper on `lookup_device` (GTMLP). Otherwise: measured now, by
        training the largest model for one epoch on cfg.device.
        """
        if is_simulate:
            return GTMLP(dataset).get_train_one_epoch_time(lookup_device)

        super_net = self._largest_model(cfg)
        super_net.init_embedding(requires_grad=True)
        super_net.to(cfg.device)
        _, train_time_epoch, _ = ModelTrainer.fully_train_arch(
            model=super_net,
            use_test_acc=False,
            epoch_num=1,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=val_loader,
            cfg=copy.deepcopy(cfg))
        del super_net
        return train_time_epoch

    def profiling_score_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        """For model selection in the database, where the filtering phase runs on the CPU."""
        return self._score_time(dataset, train_loader, cfg, is_simulate, device="cpu")

    def profiling_train_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        return self._train_time(dataset, train_loader, val_loader, cfg, is_simulate, lookup_device=cfg.device)

    def profiling(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                  cfg=None, is_simulate: bool = False) -> (float, float, int):
        """
        :return: seconds to score one model, seconds to train one model for an epoch, and the ratio N/K
                 (cfg.kn_rate, or the ratio profiled for the dataset if it is -1).
                 Simulated: the scoring time of a CPU and the training time of a GPU, as in the paper.
        """
        score_time_per_model = self._score_time(dataset, train_loader, cfg, is_simulate, device=cfg.device)
        train_time_per_epoch = self._train_time(dataset, train_loader, val_loader, cfg, is_simulate,
                                                lookup_device="gpu")
        n_k_ratio = cfg.kn_rate if cfg.kn_rate != -1 else profile_NK_trade_off(dataset)
        logger.info(f"Profiling results:  score_time_per_model={score_time_per_model},"
                    f" train_time_per_epoch={train_time_per_epoch}")
        return score_time_per_model, train_time_per_epoch, n_k_ratio

    # ---------------------------------------------------------------------- for the search strategies
    def sample_all_models(self) -> Generator[str, ModelMicroCfg, None]:
        """Every model of the space, in a random order: (id, architecture)."""
        space = [self.model_cfg.layer_choices for _ in range(self.model_cfg.num_layers)]
        print("explore all models")
        combinations = list(itertools.product(*space))
        random.shuffle(combinations)
        for ele in combinations:
            model_micro = MlpMicroCfg(list(ele))
            yield str(model_micro), model_micro

    def random_architecture_id(self) -> (str, ModelMicroCfg):
        """A random model of the space: (id, architecture)."""
        arch_encod = []
        for _ in range(self.model_cfg.num_layers):
            arch_encod.append(random.choice(self.model_cfg.layer_choices))
        model_micro = MlpMicroCfg(arch_encod)
        return str(model_micro), model_micro

    def mutate_architecture(self, parent_arch: ModelMicroCfg) -> (str, ModelMicroCfg):
        """A model that differs from the parent in the size of one random layer: (id, architecture)."""
        assert isinstance(parent_arch, MlpMicroCfg)
        child_layer_list = deepcopy(parent_arch.hidden_layer_list)

        chosen_hidden_layer_index = random.choice(list(range(len(child_layer_list))))
        while True:
            cur_layer_size = child_layer_list[chosen_hidden_layer_index]
            mutated_layer_size = random.choice(self.model_cfg.layer_choices)
            if mutated_layer_size != cur_layer_size:
                child_layer_list[chosen_hidden_layer_index] = mutated_layer_size
                new_model = MlpMicroCfg(child_layer_list)
                return str(new_model), new_model
