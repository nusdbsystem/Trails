"""
Tabular benchmark: the MLP search space on Frappe, Diabetes and Criteo.
Every model was scored once with the training-free metrics and trained once; this file looks the results up.
The data files are described in src/benchmark/store.py.
"""
from src.common.constant import Config, CommonVars
from src.config import DATASETS
from src.filtering.jacflow import jacflow_scores
from src.benchmark.store import ScoreTable, TrainedTable

# Seconds to score one model and to train one model for one epoch, measured once and typed in.
score_one_model_time_dict = {
    "cpu": {
        Config.Frappe: 0.0211558125,
        Config.UCIDataset: 0.015039052631578948,
        Config.Criteo: 0.6824370454545454
    },
    "gpu": {
        Config.Frappe: 0.013744457142857143,
        Config.UCIDataset: 0.008209692307692308,
        Config.Criteo: 0.6095493157894737
    }
}

train_one_epoch_time_dict = {
    "cpu": {
        Config.Frappe: 5.122203075885773,
        Config.UCIDataset: 4.16297769,
        Config.Criteo: 422
    },
    "gpu": {
        Config.Frappe: 2.8,
        Config.UCIDataset: 1.4,
        Config.Criteo: 125
    }
}

# Number of epochs a model is trained for in the paper (Section 6.1). A lookup never goes beyond it:
# asking for more epochs gives the result after this many. The tables themselves hold 20 epochs for Frappe,
# 40 for Diabetes and 10 for Criteo.
MAX_EPOCH = {name: dataset.epochs for name, dataset in DATASETS.items() if dataset.search_space == Config.MLPSP}


class GTMLP:
    """One instance per dataset; the tables are read once."""
    _instances = {}
    device = "cpu"

    def __new__(cls, dataset: str):
        if dataset not in cls._instances:
            instance = super(GTMLP, cls).__new__(cls)
            instance.dataset = dataset
            # training results: arrays [model, epoch], see TrainedTable
            instance.trained = TrainedTable.load(Config.MLPSP, dataset)
            # {model_id: {metric: score}}
            instance.mlp_score = ScoreTable.load(Config.MLPSP, dataset).to_dict()
            # JacFlow of every model, from its own SynFlow and NASWOT scores
            instance.mlp_jacflow = jacflow_scores(instance.mlp_score, Config.MLPSP)
            cls._instances[dataset] = instance
        return cls._instances[dataset]

    def get_all_trained_model_ids(self):
        return list(self.trained.model_ids)

    def get_all_scored_model_ids(self):
        return list(self.mlp_score.keys())

    def get_score_one_model_time(self, device: str):
        _train_time_per_epoch = score_one_model_time_dict[device].get(self.dataset)
        if _train_time_per_epoch is None:
            raise NotImplementedError
        return _train_time_per_epoch

    def get_train_one_epoch_time(self, device: str):
        _train_time_per_epoch = train_one_epoch_time_dict[device].get(self.dataset)
        if _train_time_per_epoch is None:
            raise NotImplementedError
        return _train_time_per_epoch

    def get_valid_auc(self, arch_id: str, epoch_num: int = None):
        """
        Validation AUC of a model after `epoch_num` epochs of training, and the seconds this training took.
        `epoch_num` is a number of epochs: 1 is the result after the first epoch.
        None, or more than MAX_EPOCH of the dataset, gives the result after MAX_EPOCH epochs.
        """
        if self.dataset not in MAX_EPOCH:
            raise NotImplementedError
        most = MAX_EPOCH[self.dataset]
        epochs = most if epoch_num is None else min(int(epoch_num), most)
        if epochs < 1:
            raise KeyError(f"{epoch_num} epochs: a model is trained for at least 1 epoch")
        column = epochs - 1  # the tables store the result after epoch 1 in column 0
        t_acc = self.trained.value("valid_auc", arch_id, column)
        time_usage = self.trained.value("time", arch_id, column)
        return t_acc, time_usage

    def api_get_score(self, arch_id: str) -> dict:
        score_dic = self.mlp_score[arch_id]
        return score_dic

    def get_jacflow_score(self, arch_id) -> dict:
        return {CommonVars.JACFLOW: self.mlp_jacflow[arch_id]}
