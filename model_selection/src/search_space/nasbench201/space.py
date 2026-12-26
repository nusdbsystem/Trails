"""The NAS-Bench-201 search space (Dong and Yang, ICLR 2020): cells of 4 nodes, each of the 6 edges taking one of
5 operations. 15,625 models, trained on CIFAR-10, CIFAR-100 and ImageNet16-120.

The id of a model is its number in the benchmark.
"""
import json
import os
import random
from copy import deepcopy
from typing import Generator

from torch.utils.data import DataLoader

from src.benchmark.interface import profile_NK_trade_off
from src.benchmark.image import Gt201, guess_score_time
from src.benchmark.store import architectures_file, load_architectures
from src.common.constant import Config
from src.search_space.base.model_params import ModelMicroCfg, ModelMacroCfg
from src.search_space.base.space import SpaceWrapper
from src.search_space.nasbench201.model_params import NB201MacroCfg
from src.search_space.utils.weight_initializers import init_net
from src.third_party.models import get_search_spaces, CellStructure
from src.third_party.sp201_lib import nasbench2, NASBench201API
from src.utils.resource_usage import print_memory_usage


class NB201MicroCfg(ModelMicroCfg):
    """One model of the space: its cell as a CellStructure and as the text of the benchmark (arch_hash).
    The models that sample_all_models yields carry the text only; their cell structure is empty."""

    @classmethod
    def builder(cls, encoding: str):
        data = json.loads(encoding)
        if data["cell_str"] == CellStructure([]).tostr():
            return NB201MicroCfg(CellStructure([]), data["arch_hash"])
        else:
            return NB201MicroCfg(CellStructure.str2structure(data["cell_str"]), data["arch_hash"])

    def __init__(self, cell_structure: CellStructure, arch_hash: str):
        super().__init__()
        self.cell_struct = cell_structure
        self.arch_hash = arch_hash

    def __str__(self):
        return json.dumps({
            "cell_str": self.cell_struct.tostr(),
            "arch_hash": self.arch_hash})


# every edge of the cell is a 3x3 convolution
LARGEST_ARCHITECTURE = ("|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+"
                        "|nor_conv_3x3~0|nor_conv_3x3~1|nor_conv_3x3~2|")


class ArchitectureList:
    """
    The models of NAS-Bench-201 in the numbering of the benchmark: architecture <-> model id.
    It answers the three questions the search space asks the NAS-Bench-201 file.
    """

    def __init__(self, architectures):
        self.meta_archs = list(architectures)
        self.archstr2index = {arch: index for index, arch in enumerate(self.meta_archs)}

    def __len__(self):
        return len(self.meta_archs)

    def __getitem__(self, index: int) -> str:
        return self.meta_archs[index]

    def query_index_by_arch(self, arch) -> int:
        """Model id of an architecture, given as text or as a CellStructure; -1 if there is no such model."""
        arch_str = arch if isinstance(arch, str) else arch.tostr()
        return self.archstr2index.get(arch_str, -1)


class NasBench201Space(SpaceWrapper):

    api = None  # the list of models, loaded once per process

    def __init__(self, api_loc: str, modelCfg: NB201MacroCfg):
        super().__init__(modelCfg, Config.NB201)
        self.api_loc = api_loc

    def load(self):
        """
        The search space only needs to know which architecture each model id stands for. That list is a small
        file of the benchmark data (src/benchmark/store.py). Without it, the list is taken from the
        NAS-Bench-201 file at `api_loc`, which is several GB and takes minutes to load.
        """
        if NasBench201Space.api is None:
            if os.path.exists(architectures_file(Config.NB201)):
                NasBench201Space.api = ArchitectureList(load_architectures(Config.NB201))
                return
            print("NasBench201Space load begin")
            print_memory_usage()
            NasBench201Space.api = NASBench201API(self.api_loc)
            print("NasBench201Space load done, begin to cound the size ")
            print_memory_usage()

    def __len__(self):
        return 15625

    def largest_model_id(self) -> str:
        """The model with a 3x3 convolution on every edge of the cell: the largest of the space."""
        self.load()
        return str(self.api.query_index_by_arch(LARGEST_ARCHITECTURE))

    # ------------------------------------------------------------------------------------ building models
    @classmethod
    def serialize_model_encoding(cls, arch_micro: ModelMicroCfg) -> str:
        assert isinstance(arch_micro, NB201MicroCfg)
        return str(arch_micro)

    @classmethod
    def deserialize_model_encoding(cls, model_encoding: str) -> ModelMicroCfg:
        return NB201MicroCfg.builder(model_encoding)

    @classmethod
    def new_arch_scratch(cls, arch_macro: ModelMacroCfg, arch_micro: ModelMicroCfg, bn: bool = True):
        assert isinstance(arch_micro, NB201MicroCfg)
        assert isinstance(arch_macro, NB201MacroCfg)
        architecture = nasbench2.get_model_from_arch_str(
            arch_micro.arch_hash,
            arch_macro.num_labels,
            bn,
            arch_macro.init_channels)
        init_net(architecture, arch_macro.init_w_type, arch_macro.init_b_type)
        return architecture

    def new_arch_scratch_with_default_setting(self, model_encoding: str, bn: bool):
        model_micro = NasBench201Space.deserialize_model_encoding(model_encoding)
        return NasBench201Space.new_arch_scratch(self.model_cfg, model_micro, bn)

    def new_architecture(self, arch_id: str):
        self.load()
        arch_hash = self.api[int(arch_id)]
        return NasBench201Space.new_arch_scratch(self.model_cfg, NB201MicroCfg(CellStructure([]), arch_hash), bn=True)

    # ----------------------------------------------------------------------------------------- profiling
    def profiling_score_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        """The scoring time measured for the paper."""
        return guess_score_time(self.name, dataset)

    def profiling_train_time(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                             cfg=None, is_simulate: bool = False) -> float:
        """
        Seconds per training epoch that the coordinator plans with: the first epoch of the largest model of the
        space, looked up in the benchmark. The profiling of the tabular space does the same on real data (it
        trains its largest network). No model of the space takes longer, so a plan made with this time stays
        within the budget. A typical model would not do: the filtering phase prefers large models, whose epochs
        take about 1.7 times as long as those of a randomly drawn one.
        """
        return Gt201().query_200_epoch(self.largest_model_id(), dataset, 1)[1]

    def profiling(self, dataset: str, train_loader: DataLoader = None, val_loader: DataLoader = None,
                  cfg=None, is_simulate: bool = False) -> (float, float, int):
        score_time_per_model = guess_score_time(self.name, dataset)
        train_time_per_epoch = self.profiling_train_time(dataset)
        # cfg.kn_rate sets the ratio, as on the tabular space (Figure 14 tries several ratios)
        if cfg is not None and cfg.kn_rate != -1:
            N_K_ratio = cfg.kn_rate
        else:
            N_K_ratio = profile_NK_trade_off(dataset)
        return score_time_per_model, train_time_per_epoch, N_K_ratio

    # ---------------------------------------------------------------------- for the search strategies
    def sample_all_models(self) -> Generator[str, None, None]:
        self.load()
        total_num_arch = len(self.api)
        arch_id_list = random.sample(range(total_num_arch), total_num_arch)
        for arch_id in arch_id_list:
            arch_hash = self.api[int(arch_id)]
            yield str(arch_id), NB201MicroCfg(CellStructure([]), arch_hash)

    def random_architecture_id(self) -> (str, ModelMicroCfg):
        """A random operation on each of the 6 edges of the cell."""
        self.load()
        max_nodes = 4
        op_names = get_search_spaces("tss", "nats-bench")
        while True:
            genotypes = []
            for i in range(1, max_nodes):
                xlist = []
                for j in range(i):
                    op_name = random.choice(op_names)
                    xlist.append((op_name, j))
                genotypes.append(tuple(xlist))

            arch_struc = CellStructure(genotypes)
            arch_id = self.api.query_index_by_arch(arch_struc)
            if arch_id != -1:
                return str(arch_id), NB201MicroCfg(arch_struc, self.api[int(arch_id)])

    def mutate_architecture(self, parent_arch: ModelMicroCfg) -> (str, ModelMicroCfg):
        """The parent with the operation of one random edge replaced by another operation."""
        self.load()
        assert isinstance(parent_arch, NB201MicroCfg)
        op_names = get_search_spaces("tss", "nats-bench")

        child_arch = deepcopy(parent_arch.cell_struct)
        node_id = random.randint(0, len(child_arch.nodes) - 1)
        node_info = list(child_arch.nodes[node_id])
        snode_id = random.randint(0, len(node_info) - 1)
        xop = random.choice(op_names)
        while xop == node_info[snode_id][0]:
            xop = random.choice(op_names)
        node_info[snode_id] = (xop, node_info[snode_id][1])
        child_arch.nodes[node_id] = tuple(node_info)

        arch_struc = CellStructure(child_arch.nodes)
        arch_id = self.api.query_index_by_arch(arch_struc)
        arch_hash = self.api[int(arch_id)]
        return str(arch_id), NB201MicroCfg(child_arch, arch_hash)
