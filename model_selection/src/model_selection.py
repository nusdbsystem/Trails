"""Model selection under a time budget (Section 3 of the paper): the two phases and the coordinator, put together.

    profiling       how long it takes to score one model (t1) and to train one model for an epoch (t2)
    coordination    split the budget: score N models, train the best K of them, U epochs in the first round
    filtering       score N models without training them and keep the best K        (src/filtering)
    refinement      train the K models with successive halving and keep the best    (src/refinement)

RunModelSelection offers the whole selection and each step alone:

    select_model_online      really scores and trains, on the rows of a data loader   (main.py, the database)
    select_model_simulate    looks every score and training result up in a benchmark  (the experiments)
    profile_filtering, profile_refinement, coordination, filtering_phase, refinement_phase
                             the steps, which the database functions call one by one   (pg_interface.py)
"""
import time
from typing import List

from torch.utils.data import DataLoader

from src import coordinator
from src.benchmark.interface import profile_NK_trade_off
from src.common.constant import Config
from src.filtering.runner import RunFiltering, filtering_query, filtering_score_all_query, search_limit
from src.logger import logger
from src.refinement.succhalf import SuccessiveHalving
from src.refinement.succreject import SuccessiveRejects
from src.refinement.uniform import UniformAllocation
from src.search_space.init_search_space import init_search_space

REFINEMENT_ALGORITHMS = {
    Config.SUCCHALF: SuccessiveHalving,
    Config.SUCCREJCT: SuccessiveRejects,
    Config.UNIFORM: UniformAllocation,
}


class RunModelSelection:

    def __init__(self, search_space_name: str, cfg, is_simulate: bool = False):
        """
        :param search_space_name: Config.MLPSP, Config.NB101 or Config.NB201
        :param cfg: the parameters (TrailsConfig); cfg.dataset names the dataset
        :param is_simulate: look scores and training results up in the benchmark instead of computing them
        """
        self.cfg = cfg
        self.eta = 3  # reduction factor of successive halving
        self.is_simulate = is_simulate
        self.search_space_name = search_space_name
        self.dataset = self.cfg.dataset
        self.search_space_ins = init_search_space(self.cfg)

        # the algorithm of the last refinement phase
        self.refinement_algorithm = None
        # Seconds the last refinement phase spent training the selected model (see _refine). The time budget is a
        # budget for the search; this training comes after the search and is reported apart from it.
        self.training_seconds = 0.0
        # Seconds the last selection spent profiling. The coordinator needs t1 and t2 to plan the budget, so
        # profiling comes before the budget.
        self.profiling_seconds = 0.0

    # ------------------------------------------------------------------------------- the whole selection
    def select_model_online(self, budget: float, data_loader: List[DataLoader], only_filtering: bool = False):
        """
        Model selection on the rows of data_loader, really scoring and training the models.
        :param budget: time budget for the search, in seconds
        :param data_loader: [train, valid, test]
        :param only_filtering: use the whole budget for the filtering phase
        :return: the selected model, its performance, and three times in seconds, reported apart:
                 profiling (before the budget),
                 the search that the budget plans (coordination, filtering phase, refinement phase),
                 and training the selected model after the search (see _refine), which the budget does not cover
        """
        train_loader, valid_loader, _ = data_loader

        begin_time = time.time()
        score_time_per_model, train_time_per_epoch, n_k_ratio = self._profile(data_loader)
        self.profiling_seconds = time.time() - begin_time
        logger.info(f"1. [trails] Profiling: scoring one model takes {score_time_per_model:.4f} s, "
                    f"training one model for one epoch takes {train_time_per_epoch:.2f} s")

        begin_time = time.time()
        K, U, N = self.coordination(budget, score_time_per_model, train_time_per_epoch, only_filtering, n_k_ratio)
        k_models = self.filtering_phase(N, K, train_loader=train_loader)
        best_arch, best_arch_performance, _, _ = self.refinement_phase(
            U, k_models, train_loader=train_loader, valid_loader=valid_loader,
            train_time_per_epoch=train_time_per_epoch)
        search_seconds = time.time() - begin_time - self.training_seconds

        logger.info(f"5. [trails] Selected model: {best_arch}, validation AUC {best_arch_performance:.4f}")
        logger.info(f"5. [trails] Time: profiling {self.profiling_seconds:.2f} s, search {search_seconds:.2f} s "
                    f"(time budget {budget:g} s), training of the selected model {self.training_seconds:.2f} s")
        return best_arch, best_arch_performance, self.profiling_seconds, search_seconds, self.training_seconds

    def select_model_simulate(self, budget: float, run_id: int = 0, only_filtering: bool = False,
                              run_workers: int = 1):
        """
        Model selection on a benchmark by looking everything up: the filtering phase in the stored runs
        (filtering_query), the training of the refinement phase in the benchmark. No model is built,
        scored or trained.
        :param budget: time budget in seconds
        :param run_id: which stored run of the filtering phase to use
        :param only_filtering: use the whole budget for the filtering phase and return its best model
        :param run_workers: number of workers, passed to the coordinator
        :return: the selected model;
                 the seconds used: scoring the N models (from the stored run) + epochs trained * t2;
                 the seconds the coordinator planned;
                 the epochs the coordinator planned;
                 the seconds used when each training takes the time the benchmark stores for that model.
        """
        score_time_per_model, train_time_per_epoch, n_k_ratio = self._profile()
        K, U, N, B1_planed_time, B2_planed_time, B2_all_epoch = self._schedule(
            budget, score_time_per_model, train_time_per_epoch, n_k_ratio, only_filtering, run_workers)
        print(f"Budget = {budget}, N={N}, K={K}")

        # The filtering phase, looked up. On the tabular space the system stops searching when N reaches
        # search_limit and scores the models one by one. The stored runs of the image benchmarks are searches
        # for all their steps, as at the time of the paper.
        if self.search_space_name == Config.MLPSP and N >= search_limit(self.search_space_ins):
            k_models, B1_actual_time_use = filtering_score_all_query(self.dataset, run_id, N, K)
        else:
            k_models, B1_actual_time_use = filtering_query(self.search_space_name, self.dataset, run_id, N, K)

        # the refinement phase, looked up
        best_arch, _, B2_actual_epoch_use, B2_stored_time = self.refinement_algorithm.run_refinement(U, k_models)

        return best_arch, B1_actual_time_use + B2_actual_epoch_use * train_time_per_epoch, \
               B1_planed_time + B2_planed_time, B2_all_epoch, B1_actual_time_use + B2_stored_time

    def schedule_only(self, budget: float, data_loader: List[DataLoader] = (None, None, None),
                      only_filtering: bool = False, run_workers: int = 1):
        """
        Profiling and coordination alone: what the coordinator plans for a budget.
        :return: K, U, N, the seconds planned for the filtering phase, the seconds and the epochs planned for
                 the refinement phase
        """
        score_time_per_model, train_time_per_epoch, n_k_ratio = self._profile(data_loader)
        return self._schedule(budget, score_time_per_model, train_time_per_epoch, n_k_ratio,
                              only_filtering, run_workers)

    # ------------------------------------------------------------------------------------- the steps
    def _profile(self, data_loader: List[DataLoader] = (None, None, None)) -> (float, float, int):
        """t1, t2 and the ratio N/K, as the search space profiles them (looked up when is_simulate)."""
        train_loader, valid_loader, _ = data_loader
        return self.search_space_ins.profiling(
            self.dataset, train_loader, valid_loader, self.cfg, is_simulate=self.is_simulate)

    def profile_filtering(self, data_loader: List[DataLoader] = (None, None, None)) -> float:
        """t1: seconds to score one model."""
        train_loader, valid_loader, _ = data_loader
        score_time_per_model = self.search_space_ins.profiling_score_time(
            self.dataset, train_loader, valid_loader, self.cfg, is_simulate=self.is_simulate)
        logger.info(f"1. [trails] Profiling: scoring one model takes {score_time_per_model:.4f} s")
        return score_time_per_model

    def profile_refinement(self, data_loader: List[DataLoader] = (None, None, None)) -> float:
        """t2: seconds to train one model for one epoch."""
        train_loader, valid_loader, _ = data_loader
        train_time_per_epoch = self.search_space_ins.profiling_train_time(
            self.dataset, train_loader, valid_loader, self.cfg, is_simulate=self.is_simulate)
        logger.info(f"1. [trails] Profiling: training one model for one epoch takes {train_time_per_epoch:.2f} s")
        return train_time_per_epoch

    def _schedule(self, budget: float, score_time_per_model: float, train_time_per_epoch: float,
                  n_k_ratio: int, only_filtering: bool, run_workers: int = 1):
        """Run the coordinator; the successive halving it plans with becomes self.refinement_algorithm."""
        self.refinement_algorithm = self._new_refinement_algorithm(Config.SUCCHALF, train_time_per_epoch)
        return coordinator.schedule(self.dataset, self.refinement_algorithm, budget, score_time_per_model,
                                    train_time_per_epoch, run_workers, self.search_space_ins, n_k_ratio,
                                    only_filtering)

    def coordination(self, budget: float, score_time_per_model: float, train_time_per_epoch: float,
                     only_filtering: bool, n_k_ratio: int = None) -> (int, int, int):
        """
        Split the budget between the two phases.
        :param budget: time budget in seconds
        :param score_time_per_model: t1
        :param train_time_per_epoch: t2
        :param only_filtering: use the whole budget for the filtering phase
        :param n_k_ratio: N/K; None: cfg.kn_rate, or the ratio profiled for the dataset if that is -1
        :return: K (models to train), U (epochs per model in the first round), N (models to score)
        """
        if n_k_ratio is None:
            n_k_ratio = self.cfg.kn_rate if self.cfg.kn_rate != -1 else profile_NK_trade_off(self.dataset)
        K, U, N, _, _, _ = self._schedule(budget, score_time_per_model, train_time_per_epoch, n_k_ratio,
                                          only_filtering)
        return K, U, N

    def filtering_phase(self, N: int, K: int, train_loader: DataLoader = None) -> list:
        """
        Score N models and keep the best K.
        :param train_loader: the rows the models are scored on; None: the rows are read from the database
        :return: the ids of the K best models, the best one last
        """
        logger.info(f"3. [trails] Filtering phase: score N = {N} models and keep the best K = {K}")
        begin_time = time.time()
        k_models = RunFiltering(
            cfg=self.cfg, K=K, N=N,
            search_space_ins=self.search_space_ins,
            train_loader=train_loader,
            is_simulate=self.is_simulate).run_filtering()
        logger.info(f"3. [trails] Filtering phase done in {time.time() - begin_time:.2f} s")
        return k_models

    def refinement_phase(self, U: int, k_models: list, alg_name: str = Config.SUCCHALF,
                         train_loader: DataLoader = None, valid_loader: DataLoader = None,
                         train_time_per_epoch: float = None):
        """
        Train the K models and select the best one.
        :param U: epochs per model in the first round
        :param k_models: the ids of the models
        :param alg_name: Config.SUCCHALF (the algorithm of TRAILS), Config.SUCCREJCT or Config.UNIFORM
        :param train_loader, valid_loader: the data, when the models are really trained
        :param train_time_per_epoch: t2; only the cost estimates of the algorithm need it
        :return: the selected model, its performance, the epochs trained, and the seconds of the trainings
        """
        begin_time = time.time()
        self.refinement_algorithm = self._new_refinement_algorithm(
            alg_name, train_time_per_epoch, train_loader, valid_loader)
        result = self._refine(U, k_models)
        logger.info(f"4. [trails] Refinement phase done in {time.time() - begin_time:.2f} s")
        return result

    def _new_refinement_algorithm(self, alg_name: str, train_time_per_epoch: float,
                                  train_loader: DataLoader = None, valid_loader: DataLoader = None):
        if alg_name not in REFINEMENT_ALGORITHMS:
            raise NotImplementedError(alg_name)
        # only successive halving can really train; the two others always look results up
        really_train = alg_name == Config.SUCCHALF and not self.is_simulate
        return REFINEMENT_ALGORITHMS[alg_name](
            search_space_ins=self.search_space_ins,
            dataset_name=self.dataset,
            eta=self.eta,
            time_per_epoch=train_time_per_epoch,
            cfg=self.cfg,
            is_simulate=not really_train,
            train_loader=train_loader,
            val_loader=valid_loader)

    def _refine(self, U: int, k_models: list):
        """
        Runs self.refinement_algorithm on the K models and notes in self.training_seconds how long it trained
        the selected model after the search.

        With several models the phase selects among them: all of it is search, and the winner is not trained
        further (0 seconds). With one model there is nothing left to select: this model is the selected one, and
        the algorithm trains it for all epochs to report its performance. That training is not part of the search,
        and the time budget does not cover it.
        """
        if not self.is_simulate:
            if len(k_models) == 1:
                logger.info(f"4. [trails] Refinement phase: one model is left, the selected one; training it for "
                            f"{self.refinement_algorithm.max_unit_per_model} epochs (outside the budget)")
            else:
                logger.info(f"4. [trails] Refinement phase: select one of the K = {len(k_models)} models by "
                            f"training them")
        begin_time = time.time()
        result = self.refinement_algorithm.run_refinement(U, k_models)
        self.training_seconds = time.time() - begin_time if len(k_models) == 1 else 0.0
        return result
