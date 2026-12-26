"""Lookups in the benchmark data, by search space: what the simulated model selection asks instead of scoring
and training.

    SimulateScore    the scores of the training-free metrics of a model
    SimulateTrain    the performance of a model after some epochs of training, and the seconds it took
"""
from typing import Dict, List

from src.benchmark.image import Gt201, Gt101, ImgScoreQueryApi
from src.benchmark.tabular import GTMLP
from src.common.constant import Config


def profile_NK_trade_off(dataset: str) -> int:
    """
    The ratio N/K the coordinator uses: models scored in the filtering phase per model trained in the
    refinement phase. Figure 14 tries ratios from 1 to 1024 on four datasets; about 100 is best on all.
    """
    return 100


class SimulateTrain:

    def __init__(self, space_name: str):
        """
        :param space_name: Config.NB101, Config.NB201 or Config.MLPSP
        """
        self.space_name = space_name
        self.api = None

    def get_ground_truth(self, arch_id: str, dataset: str, epoch_num: int = None, total_epoch: int = 200):
        """
        Performance of a model after `epoch_num` epochs of training and the seconds this training took.
        :param arch_id: model id
        :param dataset: dataset name
        :param epoch_num: number of trained epochs, counted from 1 (1 = after the first epoch).
                          None gives the fully trained model: 108 epochs on NAS-Bench-101, 200 on NAS-Bench-201,
                          14 on Frappe, 1 on Diabetes and 10 on Criteo.
        :param total_epoch: NAS-Bench-201 only, the training schedule to look in: 200 or 12 epochs
        :return: the performance (test accuracy on the image benchmarks, validation AUC on the tabular one)
                 and the seconds of training
        """
        if self.space_name == Config.NB101:
            self.api = Gt101()
            acc, time_usage = self.api.get_c10_test_info(arch_id, dataset, epoch_num)
            return acc, time_usage

        elif self.space_name == Config.NB201:
            self.api = Gt201()
            if total_epoch == 200:
                acc, time_usage = self.api.query_200_epoch(arch_id, dataset, epoch_num)
            else:  # 12
                acc, time_usage = self.api.query_12_epoch(arch_id, dataset, epoch_num)
            return acc, time_usage

        elif self.space_name == Config.MLPSP:
            self.api = GTMLP(dataset)
            acc, time_usage = self.api.get_valid_auc(arch_id, epoch_num)
            return acc, time_usage

        else:
            raise NotImplementedError

    def query_all_model_ids(self, dataset: str) -> List:
        """The ids of all models with training results."""
        if self.space_name == Config.NB101:
            self.api = Gt101()
        elif self.space_name == Config.NB201:
            self.api = Gt201()
        elif self.space_name == Config.MLPSP:
            self.api = GTMLP(dataset)
        return self.api.get_all_trained_model_ids()


class SimulateScore:

    def __init__(self, space_name: str, dataset_name: str):
        """
        :param space_name: Config.NB101, Config.NB201 or Config.MLPSP
        :param dataset_name: the dataset the scores were computed on
        """
        self.space_name = space_name
        if self.space_name == Config.MLPSP:
            self.api = GTMLP(dataset_name)
        else:
            self.api = ImgScoreQueryApi(self.space_name, dataset_name)

    def query_jacflow_score(self, arch_id) -> Dict:
        """{"jacflow": score}, computed from the model's own SynFlow and NASWOT scores (src/filtering/jacflow.py)."""
        return self.api.get_jacflow_score(arch_id)

    def query_all_tfmem_score(self, arch_id) -> Dict:
        """{metric: score} for every training-free metric stored for the model."""
        return self.api.api_get_score(arch_id)

    def query_all_model_ids(self, dataset) -> List:
        """The ids of all models with scores."""
        return self.api.get_all_scored_model_ids()
