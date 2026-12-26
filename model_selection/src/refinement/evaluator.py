"""The performance of one candidate model after a number of training epochs."""
from torch.utils.data import DataLoader

from src.benchmark.interface import SimulateTrain
from src.common.constant import Config
from src.logger import logger
from src.refinement.trainer import ModelTrainer
from src.search_space.base.space import SpaceWrapper


class RefinementEvaluator:

    def __init__(self, search_space_ins: SpaceWrapper, dataset: str, is_simulate: bool = True,
                 train_loader: DataLoader = None, val_loader: DataLoader = None, cfg=None):
        """
        :param search_space_ins: the search space of the models
        :param dataset: name of the dataset
        :param is_simulate: look the result up in the benchmark (True) or train the model (False)
        :param train_loader, val_loader, cfg: the data and the parameters, for training
        """
        self.search_space_ins = search_space_ins
        self.dataset = dataset
        self.is_simulate = is_simulate
        self.acc_getter = None  # the benchmark, opened at the first lookup
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg

    def evaluate(self, cand: str, epoch_per_model: int) -> (float, float):
        """
        :param cand: id of the model
        :param epoch_per_model: number of epochs it is trained for
        :return: its performance (validation AUC on tabular data, test accuracy on the image benchmarks) and
                 the seconds of the training
        """
        # models of the image benchmarks are never trained here: their results are always looked up
        if self.is_simulate or self.search_space_ins.name in [Config.NB101, Config.NB201]:
            return self._evaluate_query(cand, epoch_per_model)
        else:
            return self._evaluate_train(cand, epoch_per_model)

    def _evaluate_query(self, cand: str, epoch_per_model: int) -> (float, float):
        if self.acc_getter is None:
            self.acc_getter = SimulateTrain(space_name=self.search_space_ins.name)
        return self.acc_getter.get_ground_truth(arch_id=cand, epoch_num=epoch_per_model, dataset=self.dataset)

    def _evaluate_train(self, cand: str, epoch_per_model: int) -> (float, float):
        model = self.search_space_ins.new_architecture(cand)
        if self.search_space_ins.name == Config.MLPSP:
            model.init_embedding(cached_embedding=None, requires_grad=True)
        model.to(self.cfg.device)
        valid_auc, total_run_time, _ = ModelTrainer.fully_train_arch(
            model=model,
            use_test_acc=False,
            epoch_num=epoch_per_model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            test_loader=self.val_loader,
            cfg=self.cfg)

        logger.info(f' ----- model id: {cand}, Val_AUC : {valid_auc} Total running time: '
                    f'{total_run_time}-----')
        return float(valid_auc), total_run_time
