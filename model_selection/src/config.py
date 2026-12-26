"""
The parameters of TRAILS. Each one is defined in this file, once: its name, type, default value and meaning.

    cfg.<name>              a general parameter                      cfg.device
    cfg.<group>.<name>      a parameter of one part of the system    cfg.refinement.lr
    cfg.data.<name>         what is known about the dataset          cfg.data.nfeat      (DATASETS below)

A parameter gets its value from, in this order:
    1. the default written here;
    2. a configuration file (model_selection/config/trails.ini): the section [<group>] holds the parameters
       of a group, the section [general] the general ones;
    3. the command line: --<name> value for a general parameter, --<group>.<name> value for one of a group.

    load_config(file, dataset)   for the database functions and the refinement service: 1 and 2, and the
                                 dataset that the query names
    parse_args()                 for main.py and the experiment scripts: 1 and 3, and 2 if --config names a file
    for_dataset(dataset, ...)    for the experiments that look results up: 1, set for a dataset of the paper
"""
import argparse
import configparser
import dataclasses
import os
import random
from dataclasses import dataclass, field


def param(default, help: str):
    """One parameter: its default value and what it means."""
    return field(default=default, metadata={"help": help})


# ----------------------------------------------------------------------------------------------- the datasets
@dataclass(frozen=True)
class Dataset:
    search_space: str            # the search space its models are taken from, unless another one is named
    num_labels: int              # number of classes
    epochs: int                  # epochs a model is trained for in the paper (Section 6.2)
    nfeat: int = 0               # tabular: number of distinct feature ids
    nfield: int = 0              # tabular: number of columns
    hidden_choice_len: int = 0   # tabular: how many sizes a hidden layer of the MLP search space can take


DATASETS = {
    "frappe": Dataset("mlp_sp", num_labels=2, epochs=14, nfeat=5500, nfield=10, hidden_choice_len=20),
    "uci_diabetes": Dataset("mlp_sp", num_labels=2, epochs=1, nfeat=369, nfield=43, hidden_choice_len=20),
    "criteo": Dataset("mlp_sp", num_labels=2, epochs=10, nfeat=2100000, nfield=39, hidden_choice_len=10),
    "cifar10": Dataset("nasbench201", num_labels=10, epochs=200),
    "cifar100": Dataset("nasbench201", num_labels=100, epochs=200),
    "ImageNet16-120": Dataset("nasbench201", num_labels=120, epochs=200),
}
TABULAR_DATASETS = ["frappe", "criteo", "uci_diabetes"]
IMAGE_DATASETS = ["cifar10", "cifar100", "ImageNet16-120"]


# --------------------------------------------------------------------------------------------- the parameters
@dataclass
class SearchSpace:
    """[space] How the models of a search space are built."""
    num_layers: int = param(4, "MLP: number of hidden layers")
    nemb: int = param(10, "MLP: size of the embedding of a feature")
    init_channels: int = param(16, "NAS-Bench-101 and 201: output channels of the stem convolution")
    num_stacks: int = param(3, "NAS-Bench-101: stacks of modules")
    num_modules_per_stack: int = param(3, "NAS-Bench-101: modules per stack")
    init_w_type: str = param("none", "NAS-Bench-201: weight initialization: none, xavier, kaiming or zero")
    init_b_type: str = param("none", "NAS-Bench-201: bias initialization: none, xavier, kaiming or zero")
    arch_size: int = param(1, "NAS-Bench-201: least number of nodes of an architecture")
    api_loc: str = param("NAS-Bench-201-v1_1-096897.pth",
                         "file of the public benchmark below <base_dir>/data "
                         "(NAS-Bench-101: nasbench_only108.pkl, NAS-Bench-201: NAS-Bench-201-v1_1-096897.pth)")


@dataclass
class Filtering:
    """[filtering] The filtering phase: models are scored without training."""
    tfmem: str = param("jacflow", "the training-free metric that scores a model; all_matrix computes every metric")
    models_explore: int = param(10, "number of models to score, for the scripts that score a given number")
    population_size: int = param(10, "regularized evolution: models in the population")
    sample_size: int = param(3, "regularized evolution: models drawn from the population for one mutation")
    embedding_cache: bool = param(True, "MLP: build the embedding once and share it among the scored models")


@dataclass
class Refinement:
    """[refinement] The refinement phase: the models that are left are trained."""
    epoch: int = param(20, "most epochs a model is trained for")
    lr: float = param(0.001, "learning rate")
    iter_per_epoch: int = param(200, "mini-batches that make one epoch")
    report_freq: int = param(30, "the training log gets a line every so many mini-batches")


@dataclass
class Loader:
    """[loader] How the data is read."""
    batch_size: int = param(32, "rows in a mini-batch")
    workers: int = param(1, "processes that load data")
    max_load: int = param(-1, "read at most this many rows of a data file; -1: all of them")


@dataclass
class Database:
    """[database] The PostgreSQL server that holds the data."""
    name: str = param("pg_extension", "database")
    user: str = param("postgres", "user")
    host: str = param("localhost", "host")
    port: int = param(28814, "port")


@dataclass
class Services:
    """[services] The two services of the refinement phase on a GPU server."""
    cache_url: str = param("http://localhost:8093/", "cache service (cache_service/cache_service.py)")
    refinement_url: str = param("http://localhost:8095/", "refinement service (model_selection/refinement_service.py)")


@dataclass
class TrailsConfig:
    """[general]"""
    dataset: str = param("frappe", "one of " + ", ".join(DATASETS))
    search_space: str = param("", "mlp_sp, nasbench101 or nasbench201; empty: the search space of the dataset")
    budget: int = param(100, "time budget of the model selection, in seconds")
    kn_rate: int = param(-1, "N/K, the models scored per model trained; -1: the ratio profiled for the dataset")
    is_simulate: bool = param(True, "look scores and training results up in the benchmark (True) "
                                    "or really score and train (False)")
    device: str = param("cpu", "cpu or cuda:<n>")
    base_dir: str = param("../exp_data/", "the data folder: benchmark/ and data/<dataset>/")
    result_dir: str = param("./experiments/out/", "where a script writes its results")
    log_folder: str = param("log_debug", "where the logs go")
    log_name: str = param("main_T_100s", "name of the log file")

    space: SearchSpace = field(default_factory=SearchSpace)
    filtering: Filtering = field(default_factory=Filtering)
    refinement: Refinement = field(default_factory=Refinement)
    loader: Loader = field(default_factory=Loader)
    database: Database = field(default_factory=Database)
    services: Services = field(default_factory=Services)

    @property
    def dataset_dir(self) -> str:
        """The folder with the files of the dataset cfg.dataset (tabular: train.libsvm, valid.libsvm, test.libsvm)."""
        return os.path.join(self.base_dir, "data", self.dataset)

    @property
    def data(self) -> Dataset:
        """What is known about the dataset cfg.dataset."""
        if self.dataset not in DATASETS:
            raise KeyError(f"unknown dataset {self.dataset!r}: add it to DATASETS in model_selection/src/config.py")
        return DATASETS[self.dataset]


# -------------------------------------------------------------------------------- reading files and the command line
GENERAL = "general"


def _groups(cfg: TrailsConfig) -> dict:
    """{section: the object that holds its parameters}"""
    groups = {GENERAL: cfg}
    groups.update({f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if dataclasses.is_dataclass(f.type)})
    return groups


def _params(group) -> list:
    """The parameters of a group, as dataclass fields."""
    return [f for f in dataclasses.fields(group) if not dataclasses.is_dataclass(f.type)]


def _to_bool(text) -> bool:
    if isinstance(text, bool):
        return text
    if text.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if text.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def _from_text(kind: type):
    return _to_bool if kind is bool else kind


def _finish(cfg: TrailsConfig) -> TrailsConfig:
    cfg.search_space = cfg.search_space or cfg.data.search_space
    return cfg


def read_file(cfg: TrailsConfig, path: str) -> None:
    """Take the values of a configuration file. A section or a parameter that is not defined above is an error."""
    parser = configparser.ConfigParser()
    if not parser.read(path):
        raise FileNotFoundError(f"configuration file not found: {path} (current folder: {os.getcwd()})")
    groups = _groups(cfg)
    for section in parser.sections():
        if section not in groups:
            raise ValueError(f"{path}: unknown section [{section}]; the sections are {', '.join(groups)}")
        kinds = {f.name: f.type for f in _params(groups[section])}
        for name, text in parser.items(section):
            if name not in kinds:
                raise ValueError(f"{path}: unknown parameter {name} in [{section}]")
            setattr(groups[section], name, _from_text(kinds[name])(text))


def load_config(config_file: str = None, dataset: str = None) -> TrailsConfig:
    """The defaults, then the configuration file, then the dataset named by the caller."""
    cfg = TrailsConfig()
    if config_file:
        read_file(cfg, config_file)
    if dataset:
        cfg.dataset = dataset
    return _finish(cfg)


def _flag(section: str, name: str) -> str:
    return name if section == GENERAL else f"{section}.{name}"


def arg_parser(description: str = None) -> argparse.ArgumentParser:
    """A command line with every parameter as an option. A script adds the options that only it has."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="configuration file; options of the command line take precedence")
    for section, group in _groups(TrailsConfig()).items():
        for f in _params(group):
            parser.add_argument("--" + _flag(section, f.name), type=_from_text(f.type), default=argparse.SUPPRESS,
                                metavar=f.type.__name__.upper(), help=f"{f.metadata['help']} (default: {f.default})")
    return parser


def from_args(cli: argparse.Namespace) -> TrailsConfig:
    """The defaults, then the file of --config, then the options given on the command line."""
    cfg = TrailsConfig()
    if cli.config:
        read_file(cfg, cli.config)
    for section, group in _groups(cfg).items():
        for f in _params(group):
            if hasattr(cli, _flag(section, f.name)):
                setattr(group, f.name, getattr(cli, _flag(section, f.name)))
    return _finish(cfg)


def parse_args(argv: list = None) -> TrailsConfig:
    """The parameters from the command line. The random generators are seeded, as the scripts expect."""
    seed_everything()
    return from_args(arg_parser().parse_args(argv))


def for_dataset(dataset: str, base_dir: str) -> TrailsConfig:
    """
    The defaults, set for one dataset of the paper and for experiments that look results up (is_simulate).
    Models are trained for the epochs of the paper: 14 on Frappe, 1 on Diabetes, 10 on Criteo, 200 on
    NAS-Bench-201. The command line is not read. The random generators are seeded.
    """
    seed_everything()
    cfg = TrailsConfig(dataset=dataset, base_dir=base_dir, is_simulate=True)
    cfg.refinement.epoch = cfg.data.epochs
    return _finish(cfg)


def seed_everything(seed=2201):
    ''' [reference] https://gist.github.com/KirillVladimirov/005ec7f762293d2321385580d3dbe335 '''
    import numpy as np
    import torch
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
