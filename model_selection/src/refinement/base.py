"""What the three algorithms of the refinement phase share.

An algorithm gets K candidate models and trains them in rounds, giving fewer models more epochs, until one is
left. `RefinementAlgorithm` holds the common parts: how a candidate is trained or looked up (RefinementEvaluator),
the cost of a schedule in seconds, and the choice of the first round's epochs for a given time.

All epochs are numbers of epochs (1 = one epoch of training), and `cfg.refinement.epoch` is the most a model is
trained for. Every round trains its candidates from the start: a round with c candidates and e epochs costs
c * e epochs.
"""
from abc import ABC, abstractmethod

from torch.utils.data import DataLoader

from src.common.constant import Config
from src.refinement.evaluator import RefinementEvaluator
from src.search_space.base.space import SpaceWrapper


class RefinementAlgorithm(ABC):
    name: str  # Config.SUCCHALF, Config.SUCCREJCT or Config.UNIFORM

    def __init__(self, search_space_ins: SpaceWrapper, dataset_name: str, eta: int, time_per_epoch: float,
                 cfg=None, is_simulate: bool = True, train_loader: DataLoader = None,
                 val_loader: DataLoader = None):
        """
        :param search_space_ins: the search space of the candidates
        :param dataset_name: the dataset they are trained on
        :param eta: reduction factor of successive halving
        :param time_per_epoch: seconds to train one model for one epoch, for the cost of a schedule
        :param cfg: the parameters; cfg.refinement.epoch is the most a model is trained for
        :param is_simulate: look training results up in the benchmark instead of training
        :param train_loader, val_loader: the data, when the models are really trained
        """
        self.is_simulate = is_simulate
        self._evaluator = RefinementEvaluator(search_space_ins, dataset_name, is_simulate=is_simulate,
                                              train_loader=train_loader, val_loader=val_loader, cfg=cfg)
        self.eta = eta
        self.max_unit_per_model = cfg.refinement.epoch
        self.time_per_epoch = time_per_epoch

    @staticmethod
    @abstractmethod
    def pre_calculate_epoch_required(K: int, U: int, eta: int = 3, max_unit_per_model: int = 200) -> int:
        """
        The cost of a schedule, without running it.
        :param K: number of candidates
        :param U: epochs per candidate in the first round
        :param eta: reduction factor (successive halving)
        :param max_unit_per_model: the most epochs a model is trained for
        :return: the epochs trained in all rounds together
        """
        raise NotImplementedError

    @abstractmethod
    def run_refinement(self, U: int, candidates_m: list) -> (str, float, int, float):
        """
        :param U: epochs per candidate in the first round
        :param candidates_m: the ids of the candidates
        :return: the selected model, its performance, the epochs trained in all rounds together, and the
                 seconds the trainings took (looked up: the seconds the benchmark stores for them)
        """
        raise NotImplementedError

    def pre_calculate_time_required(self, K: int, U: int) -> (int, float):
        """The cost of a schedule in epochs and in seconds."""
        all_epoch = self.pre_calculate_epoch_required(
            K=K, U=U, eta=self.eta, max_unit_per_model=self.max_unit_per_model)
        return all_epoch, all_epoch * self.time_per_epoch

    def schedule_budget_per_model_based_on_T(self, space_name: str, fixed_time_budget: float, K_: int) -> int:
        """
        The largest number of epochs for the first round such that the whole schedule for K_ candidates fits
        into the time. Used where only the refinement phase is studied (Figure 13).
        :param space_name: the search space; NAS-Bench-101 stores results after 4, 12, 36 and 108 epochs only
        :param fixed_time_budget: seconds
        :param K_: number of candidates
        """
        if space_name == Config.NB101:
            U_options = [4, 12, 36, 108]
        else:
            U_options = list(range(1, 200))

        history = []
        for U in U_options:
            expected_time_used = self.pre_calculate_epoch_required(
                K_, U, eta=self.eta, max_unit_per_model=self.max_unit_per_model) * self.time_per_epoch
            if expected_time_used > fixed_time_budget:
                break
            else:
                history.append(U)
        if len(history) == 0:
            raise ValueError(f"{fixed_time_budget} is too small for current config")
        return history[-1]
