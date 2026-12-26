"""The filtering phase: score N models with the training-free metric and return the K best.

Run (RunFiltering): a search strategy proposes a model, the evaluator scores it (computed, or looked up in
the benchmark), and the score is fed back to the strategy, N times.
Looked up (filtering_query, filtering_score_all_query): on a benchmark the experiments repeat this phase
thousands of times, so the runs are stored once and read here.
"""
import json

import numpy as np
from torch.utils.data import DataLoader

from src.benchmark.store import FilterTrace
from src.common.constant import Config
from src.common.structure import ModelAcquireData
from src.filtering.evaluator import FilteringEvaluator
from src.filtering.search.controller import SampleController
from src.filtering.search.regularized_ea import RegularizedEASampler
from src.filtering.search.sequence import SequenceSampler
from src.logger import logger
from src.search_space.base.space import SpaceWrapper

_filter_traces = {}  # (search space, dataset) -> FilterTrace
_all_scores = {}  # tabular dataset -> (model ids, JacFlow of each)


def search_limit(search_space_ins: SpaceWrapper) -> int:
    """
    The filtering phase searches with regularized evolution while N is below this number. From this number on
    it scores the models of the space one by one in a random order instead (SequenceSampler).
    """
    longest_search = 100000 if search_space_ins.name == Config.MLPSP else 8000
    return min(len(search_space_ins), longest_search)


def stored_filter_runs(space_name, dataset) -> FilterTrace:
    """The stored runs of the filtering phase on a benchmark; the file is read once."""
    if (space_name, dataset) not in _filter_traces:
        _filter_traces[(space_name, dataset)] = FilterTrace.load(space_name, dataset)
    return _filter_traces[(space_name, dataset)]


def filtering_query(space_name, dataset, run_id, N, K) -> (list, float):
    """
    The filtering phase on a benchmark, looked up instead of run: the first N steps of a stored run of the
    search (FilterTrace of src/benchmark/store.py, made by experiments/benchmark/filter_runs.py).
    A search of N steps is the first N steps of a longer search from the same start, so one stored run
    answers every N up to its length.
    :param space_name: search space
    :param dataset: dataset
    :param run_id: which of the stored runs
    :param N: number of models scored
    :param K: number of models to return
    :return: the ids of the K best models after N models were scored (the best one last), and the seconds
             the scoring of the N models took.
    """
    _, candidates, current_time = stored_filter_runs(space_name, dataset).after(run_id, N, keep=K)
    return [str(ele) for ele in candidates], current_time


def filtering_score_all_query(dataset, run_id, N, K) -> (list, float):
    """
    The filtering phase on the tabular benchmark when N has reached search_limit, looked up instead of run:
    the first N models of the space in a random order. The order is drawn from run_id, so a larger N of the
    same run scores the models of a smaller N and more.
    :return: as filtering_query. Of two models with the same score, the one scored later ranks higher,
             as in the controller (src/filtering/search/controller.py).
    """
    from src.benchmark.tabular import GTMLP

    api = GTMLP(dataset)
    if dataset not in _all_scores:
        _all_scores[dataset] = (np.array(list(api.mlp_jacflow.keys())),
                                np.array(list(api.mlp_jacflow.values()), dtype=np.float64))
    model_ids, scores = _all_scores[dataset]
    scored = np.random.default_rng(run_id).permutation(len(model_ids))[:N]
    best = scored[np.argsort(scores[scored], kind="stable")[-K:]]
    return model_ids[best].tolist(), len(scored) * api.get_score_one_model_time("cpu")


class RunFiltering:

    def __init__(self, cfg, K: int, N: int, search_space_ins: SpaceWrapper,
                 train_loader: DataLoader = None, is_simulate: bool = False):
        """
        :param cfg: the configuration (cfg.filtering: metric, population size and sample size of the search)
        :param K: number of models to return
        :param N: number of models to score
        :param search_space_ins: the search space
        :param train_loader: the data the models are scored on; not needed when is_simulate
        :param is_simulate: look the scores up in the benchmark instead of computing them
        """
        self.K = K
        self.N = N
        self.cfg = cfg
        self.search_space_ins = search_space_ins

        if self.N >= search_limit(self.search_space_ins):
            print("Explore all models")
            strategy = SequenceSampler(self.search_space_ins)
        else:
            strategy = RegularizedEASampler(self.search_space_ins,
                                            population_size=self.cfg.filtering.population_size,
                                            sample_size=self.cfg.filtering.sample_size)
        self.sampler = SampleController(strategy)

        self._evaluator = FilteringEvaluator(device=self.cfg.device,
                                             num_label=self.cfg.data.num_labels,
                                             dataset_name=self.cfg.dataset,
                                             search_space_ins=self.search_space_ins,
                                             train_loader=train_loader,
                                             is_simulate=is_simulate,
                                             metrics=self.cfg.filtering.tfmem,
                                             database=self.cfg.database)

    def run_filtering(self) -> list:
        """
        Score N models and keep the best.
        :return: the ids of the K best models, the best one last
        """
        explored_n = 0
        last_scored = None  # (model id, {metric: score}) of the last model scored, for the log

        while explored_n < self.N:
            arch_id, arch_micro = self.sampler.sample_next_arch()
            if arch_id is None:  # the sequence sampler has gone through the whole space
                break
            explored_n += 1

            model = ModelAcquireData(model_id=str(arch_id),
                                     model_encoding=self.search_space_ins.serialize_model_encoding(arch_micro))
            try:
                model_score = self._evaluator.evaluate(model)
            except KeyError:
                # looked up: the benchmark has no score for a few models; they count as explored
                continue
            last_scored = (model.model_id, model_score)

            if explored_n % 100 == 0:
                self._log_progress(explored_n, last_scored)

            self.sampler.fit_sampler(model.model_id, model_score)

        if explored_n % 100 != 0:  # otherwise the loop has just logged this line
            self._log_progress(explored_n, last_scored)
        return self.sampler.get_current_top_k_models(self.K)

    @staticmethod
    def _log_progress(explored_n: int, last_scored):
        model_id, model_score = last_scored if last_scored is not None else (None, None)
        logger.info(f"3. [trails] Filtering phase: {explored_n} models scored; last: "
                    f"{model_id} {json.dumps(model_score)}")
