"""
Image benchmarks: NAS-Bench-201 (CIFAR-10, CIFAR-100, ImageNet16-120) and NAS-Bench-101 (CIFAR-10).
Every model was scored once with the training-free metrics; its training results come from the public
benchmarks. This file looks the results up. The data files are described in src/benchmark/store.py.
"""
import random
from src.common.constant import Config, CommonVars
from src.filtering.jacflow import jacflow_scores
from src.benchmark.singleton import Singleton
from src.benchmark.store import ScoreTable, TrainedTable


def guess_score_time(search_space_m: str, dataset: str) -> float:
    """Seconds to score one model: drawn from the range of the times measured for the paper."""
    if search_space_m == Config.NB101:
        return Gt101.guess_score_time()
    if search_space_m == Config.NB201:
        return Gt201.guess_score_time(dataset)


def guess_train_one_epoch_time(search_space_m: str, dataset: str) -> float:
    """Seconds to train one model for one epoch, from the training times of the benchmark."""
    if search_space_m == Config.NB101:
        return Gt101().guess_train_one_epoch_time()
    if search_space_m == Config.NB201:
        return Gt201().guess_train_one_epoch_time(dataset)
    raise NotImplementedError


class ImgScoreQueryApi:
    """Scores of the training-free metrics. One instance per (search space, dataset); the table is read once."""
    _instances = {}

    def __new__(cls, search_space_name: str, dataset: str):
        if (search_space_name, dataset) not in cls._instances:
            instance = super(ImgScoreQueryApi, cls).__new__(cls)
            instance.search_space_name, instance.dataset = search_space_name, dataset
            # {model_id: {metric: score}}
            instance.data = ScoreTable.load(search_space_name, dataset).to_dict()
            # JacFlow of every model, from its own SynFlow and NASWOT scores
            instance.jacflow = jacflow_scores(instance.data, search_space_name)
            cls._instances[(search_space_name, dataset)] = instance
        return cls._instances[(search_space_name, dataset)]

    def api_get_score(self, arch_id: str, tfmem: str = None):
        if tfmem is None:
            return self.data[arch_id]
        else:
            return {tfmem: float(self.data[arch_id][tfmem])}

    def is_arch_inside_data(self, arch_id):
        return arch_id in self.data

    def get_all_scored_model_ids(self):
        return list(self.data.keys())

    def get_jacflow_score(self, arch_id) -> dict:
        return {CommonVars.JACFLOW: self.jacflow[arch_id]}


class Gt201(metaclass=Singleton):
    """
    Training results of NAS-Bench-201. Each model was trained with a 200-epoch and a 12-epoch schedule.
    A lookup takes the number of trained epochs: 1 is the result after the first epoch.
    """

    @classmethod
    def guess_score_time(cls, dataset=Config.c10):
        return random.randint(3315, 4502) * 0.0001

    def __init__(self):
        self._tables = {}

    def _table(self, dataset) -> TrainedTable:
        if dataset not in self._tables:
            self._tables[dataset] = TrainedTable.load(Config.NB201, dataset)
        return self._tables[dataset]

    def _query(self, arch_id, dataset, epoch_num, schedule, suffix):
        """`epoch_num`: number of trained epochs. None, or more than the schedule has, gives the last epoch."""
        epochs = schedule if epoch_num is None else min(int(epoch_num), schedule)
        if epochs < 1:
            raise KeyError(f"{epoch_num} epochs: a model is trained for at least 1 epoch")
        column = epochs - 1  # the tables store the result after epoch 1 in column 0
        table = self._table(dataset)
        t_acc = table.value("test_accuracy" + suffix, arch_id, column)
        time_usage = table.value("time" + suffix, arch_id, column)
        return t_acc, time_usage

    def query_200_epoch(self, arch_id: str, dataset, epoch_num: int = None):
        """Test accuracy after `epoch_num` epochs of the 200-epoch schedule, and the seconds this training took."""
        return self._query(arch_id, dataset, epoch_num, 200, "")

    def query_12_epoch(self, arch_id: str, dataset, epoch_num: int = None):
        """The same for the 12-epoch schedule."""
        return self._query(arch_id, dataset, epoch_num, 12, "_hp12")

    def count_models(self):
        return len(self._table(Config.c10))

    def guess_train_one_epoch_time(self, dataset):
        """Seconds of the first epoch of a randomly drawn model, in the table the training results are taken from."""
        arch_id = random.randint(0, self.count_models() - 1)  # model ids are 0 .. 15624
        return self._table(dataset).value("time", arch_id, 0)

    def get_all_trained_model_ids(self):
        # 201 all data has the same model set.
        return list(self._table(Config.c10).model_ids)


class Gt101(metaclass=Singleton):
    """Training results of NAS-Bench-101 on CIFAR-10, stored after 4, 12, 36 and 108 epochs."""

    STORED_EPOCHS = [4, 12, 36, 108]

    @classmethod
    def guess_score_time(cls):
        return random.randint(1169, 1372) * 0.0001

    def __init__(self):
        self.table = TrainedTable.load(Config.NB101, Config.c10)

    def get_c10_test_info(self, arch_id: str, dataset: str = Config.c10, epoch_num: int = 108):
        """
        Test accuracy and seconds of training.
        `epoch_num` is the number of trained epochs. The result is that of the last stored epoch not after it:
        None or 108 and more gives 108 epochs, 36 to 107 gives 36, 12 to 35 gives 12, anything less gives 4.
        """
        if dataset != Config.c10:
            raise ValueError("NB101 only have c10 results")

        if epoch_num is None or epoch_num >= 108:
            epoch_num = 108
        elif epoch_num >= 36:
            epoch_num = 36
        elif epoch_num >= 12:
            epoch_num = 12
        else:
            epoch_num = 4
        column = self.STORED_EPOCHS.index(epoch_num)
        t_acc = self.table.value("test_accuracy", arch_id, column)
        time_usage = self.table.value("time", arch_id, column)
        return t_acc, time_usage

    def count_models(self):
        return len(self.table)

    def guess_train_one_epoch_time(self):
        """The longest 4-epoch training time among 15,000 randomly drawn models (the benchmark stores no single epoch)."""
        keys = random.sample(self.table.model_ids, 15000)
        rows = [self.table.row[arch_id] for arch_id in keys]
        return max(0, float(self.table["time"][rows, 0].max()))

    def get_all_trained_model_ids(self):
        return list(self.table.model_ids)
