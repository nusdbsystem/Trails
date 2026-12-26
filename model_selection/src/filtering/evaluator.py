"""The evaluator of the filtering phase: the score of one model, computed or looked up.

Computed (is_simulate = False): the model is built, one mini-batch is read, and the training-free metric is
computed; every part is timed (Figure 11 is drawn from these times). The mini-batch comes from
    a data loader             outside the database, with the data in files (main.py);
    SQL                       outside the database, with the data in PostgreSQL (the baseline of Figure 11);
    the database extension    inside the database: the extension reads the rows and passes them along ("spi").
Looked up (is_simulate = True): the score is read from the benchmark data.
"""
import time
from typing import List, Tuple

import psycopg2
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.benchmark.interface import SimulateScore
from src.common.constant import Config, CommonVars
from src.common.structure import ModelAcquireData
from src.data import image_loader
from src.filtering.jacflow import jacflow_score
from src.filtering.metrics import METRICS
from src.search_space.base.space import SpaceWrapper

# How the benchmark scores behind Table 2 were computed, and so how models are scored offline
# (experiments/benchmark/score_models.py). Checked against the stored score files of Frappe, Diabetes and Criteo:
#   * the linear layers of the MLP are initialised with Xavier;
#   * SynFlow uses a model without batch norm and an all-ones input of one row, the other metrics a model with batch norm;
#   * scores keep their sign, and a score that cannot be computed is stored as -1e8 (see Metric.score_timed).
BENCHMARK_MLP_INIT = "xavier"


class FilteringEvaluator:

    def __init__(self, device: str, num_label: int, dataset_name: str,
                 search_space_ins: SpaceWrapper,
                 train_loader: DataLoader, is_simulate: bool, metrics: str = CommonVars.JACFLOW,
                 enable_cache: bool = False, database=None,
                 data_source: str = "sql"):
        """
        :param device: "cpu" or "cuda:<n>"
        :param num_label: number of classes of the dataset
        :param dataset_name: name of the dataset
        :param search_space_ins: the search space of the models
        :param train_loader: the data; None when the rows come from the database
        :param is_simulate: look the scores up in the benchmark instead of computing them
        :param metrics: the training-free metric: a name of METRICS, "jacflow", or "all_matrix" for all of METRICS
        :param enable_cache: tabular data: build the embedding layer once and share it among the models
        :param database: how to connect to the database (cfg.database), for data_source = "sql"
        :param data_source: where the rows come from when train_loader is None: "sql" or "spi"
        """
        self.metrics = metrics
        self.is_simulate = is_simulate
        self.score_getter = None  # the benchmark, opened at the first lookup

        self.dataset_name = dataset_name
        self.train_loader = train_loader
        self.num_labels = num_label
        self.search_space_ins = search_space_ins
        self.device = device

        self.enable_cache = enable_cache
        self.model_cache = None  # the shared embedding layer

        # Seconds per scored model, part by part ("track_..."), and their totals, filled in by
        # summarise_time_usage. The names are those of the result files of Figure 11.
        self.time_usage = {
            "model_id": [],

            "latency": 0.0,
            "io_latency": 0.0,
            "compute_latency": 0.0,

            "track_compute": [],  # computing the metric
            "track_io_model_init": [],  # building the model
            "track_io_model_load": [],  # moving the model to the GPU
            "track_io_res_load": [],  # getting the score back from the GPU
            "track_io_data_retrievel": [],  # reading the mini-batch
            "track_io_data_preprocess": [],  # turning the rows into tensors
        }

        self.database = database
        self.data_source = data_source
        self.conn = None  # the database connection of data_source = "sql"
        self.last_id = -1  # the id of the last row read with SQL

        # with a data loader, every model is scored on the same mini-batch
        self.cached_mini_batch = None
        self.cached_mini_batch_target = None

    def evaluate(self, model: ModelAcquireData) -> dict:
        """
        :param model: the model to score
        :return: {metric: score}
        """
        if not self.is_simulate:
            return self._evaluate_online(model)
        if self.metrics == CommonVars.JACFLOW:
            return self._lookup().query_jacflow_score(arch_id=model.model_id)
        score = self._lookup().query_all_tfmem_score(arch_id=model.model_id)
        return {self.metrics: abs(float(score[self.metrics]))}

    def summarise_time_usage(self) -> dict:
        """Fills in the totals of the times tracked per model and returns time_usage.
        The first two models are left out: they warm up."""
        total = lambda key: sum(self.time_usage[key][2:])
        self.time_usage["io_latency"] = \
            total("track_io_model_load") + total("track_io_model_init") + total("track_io_res_load") + \
            total("track_io_data_retrievel") + total("track_io_data_preprocess")
        self.time_usage["compute_latency"] = total("track_compute")
        self.time_usage["latency"] = self.time_usage["io_latency"] + self.time_usage["compute_latency"]
        self.time_usage["avg_compute_latency"] = \
            self.time_usage["compute_latency"] / len(self.time_usage["track_compute"][2:])
        return self.time_usage

    def if_cuda_avaiable(self) -> bool:
        return "cuda" in self.device

    # ------------------------------------------------------------------------------------- looking up
    def _lookup(self) -> SimulateScore:
        if self.score_getter is None:
            self.score_getter = SimulateScore(space_name=self.search_space_ins.name,
                                              dataset_name=self.dataset_name)
        return self.score_getter

    # -------------------------------------------------------------------------------------- computing
    def _new_model_for_scoring(self, model_encoding: str, alg: str):
        """
        Build a model for one training-free metric, in the setting of the benchmark scores (see
        BENCHMARK_MLP_INIT): without batch norm for SynFlow, with batch norm for the other metrics.
        """
        bn = alg != CommonVars.PRUNE_SYNFLOW
        if self.search_space_ins.name == Config.MLPSP:
            new_model = self.search_space_ins.new_arch_scratch_with_default_setting(
                model_encoding, bn=bn, init_method=BENCHMARK_MLP_INIT)
        else:
            new_model = self.search_space_ins.new_arch_scratch_with_default_setting(model_encoding, bn=bn)

        # The embedding layer of an MLP is the slow part to build. With the cache, the first model builds it
        # and the later ones share it.
        if self.search_space_ins.name == Config.MLPSP:
            if self.enable_cache:
                new_model.init_embedding(self.model_cache)
                if self.model_cache is None:
                    self.model_cache = new_model.embedding.to(self.device)
            else:
                new_model.init_embedding()
        return new_model

    def _evaluate_online(self, model_acquire: ModelAcquireData) -> dict:
        """Build the model, read a mini-batch, compute the metric; the parts are timed in self.time_usage."""
        model_encoding = model_acquire.model_encoding

        # 1. a mini-batch
        mini_batch, mini_batch_targets, data_load_time_usage, data_pre_process_time = \
            self._retrieve_data(model_acquire)
        self.time_usage["track_io_data_retrievel"].append(data_load_time_usage)

        # 2. the metric
        if self.metrics == CommonVars.ALL_EVALUATOR:
            # every metric of METRICS, each on a model of its own; not timed
            model_score = {}
            for alg, metric in METRICS.items():
                new_model = self._new_model_for_scoring(model_encoding, alg)
                new_model = new_model.to(self.device)

                batch = self._metric_input(mini_batch, alg, new_model)

                _score, _ = metric.score_timed(
                    arch=new_model,
                    device=self.device,
                    space_name=self.search_space_ins.name,
                    batch_data=batch,
                    batch_labels=mini_batch_targets)

                model_score[alg] = float(_score)

                if "cuda" in self.device:
                    torch.cuda.empty_cache()

        elif self.metrics == CommonVars.JACFLOW:
            # JacFlow as the benchmark scores were computed (see BENCHMARK_MLP_INIT): its two scores come from
            # two models of the same architecture, SynFlow from one without batch norm on an all-ones input of
            # one row, NASWOT from one with batch norm on the batch of data.
            begin = time.time()
            synflow_model = self._new_model_for_scoring(model_encoding, CommonVars.PRUNE_SYNFLOW)
            naswot_model = self._new_model_for_scoring(model_encoding, CommonVars.NAS_WOT)
            self.time_usage["track_io_model_init"].append(time.time() - begin)

            if self.if_cuda_avaiable():
                begin = time.time()
                synflow_model = synflow_model.to(self.device)
                naswot_model = naswot_model.to(self.device)
                torch.cuda.synchronize()
                self.time_usage["track_io_model_load"].append(time.time() - begin)
            else:
                self.time_usage["track_io_model_load"].append(0)

            begin = time.time()
            all_one_mini_batch = self._metric_input(mini_batch, CommonVars.PRUNE_SYNFLOW, synflow_model)
            self.time_usage["track_io_data_preprocess"].append(data_pre_process_time + time.time() - begin)

            _score_1, compute_time1 = METRICS[CommonVars.PRUNE_SYNFLOW].score_timed(
                arch=synflow_model,
                device=self.device,
                space_name=self.search_space_ins.name,
                batch_data=all_one_mini_batch,
                batch_labels=mini_batch_targets)

            _score_2, compute_time2 = METRICS[CommonVars.NAS_WOT].score_timed(
                arch=naswot_model,
                device=self.device,
                space_name=self.search_space_ins.name,
                batch_data=mini_batch,
                batch_labels=mini_batch_targets)

            self.time_usage["track_compute"].append(compute_time1 + compute_time2)
            self.time_usage["model_id"].append(model_encoding)

            # JacFlow of this model alone: its two scores, added with the weights of the search space
            if self.if_cuda_avaiable():
                begin = time.time()
                _score = jacflow_score(float(_score_1), float(_score_2), self.search_space_ins.name)
                torch.cuda.synchronize()
                self.time_usage["track_io_res_load"].append(time.time() - begin)
            else:
                _score = jacflow_score(float(_score_1), float(_score_2), self.search_space_ins.name)
                self.time_usage["track_io_res_load"].append(0)

            model_score = {self.metrics: _score}
            del synflow_model, naswot_model

        else:
            # one metric of METRICS
            begin = time.time()
            new_model = self._new_model_for_scoring(model_encoding, self.metrics)
            self.time_usage["track_io_model_init"].append(time.time() - begin)

            if self.if_cuda_avaiable():
                begin = time.time()
                new_model = new_model.to(self.device)
                torch.cuda.synchronize()
                self.time_usage["track_io_model_load"].append(time.time() - begin)
            else:
                self.time_usage["track_io_model_load"].append(0)

            begin = time.time()
            mini_batch = self._metric_input(mini_batch, self.metrics, new_model)
            self.time_usage["track_io_data_preprocess"].append(data_pre_process_time + time.time() - begin)

            _score, compute_time = METRICS[self.metrics].score_timed(
                arch=new_model,
                device=self.device,
                space_name=self.search_space_ins.name,
                batch_data=mini_batch,
                batch_labels=mini_batch_targets)

            self.time_usage["track_compute"].append(compute_time)

            if self.if_cuda_avaiable():
                begin = time.time()
                _score = float(_score)
                torch.cuda.synchronize()
                self.time_usage["track_io_res_load"].append(time.time() - begin)
            else:
                _score = float(_score)
                self.time_usage["track_io_res_load"].append(0)

            model_score = {self.metrics: _score}  # signed, as the benchmark stores it
            del new_model
        return model_score

    def _metric_input(self, mini_batch, metric: str, new_model: nn.Module):
        """
        What the metric takes as input: the mini-batch, except for SynFlow, which takes one row of all ones
        (as in its paper): an image of ones, or for tabular data an embedding of ones.
        """
        if metric == CommonVars.PRUNE_SYNFLOW:
            if isinstance(mini_batch, torch.Tensor):
                feature_dim = list(mini_batch[0, :].shape)
                mini_batch = torch.ones([1] + feature_dim).float().to(self.device)  # [1, channel, height, width]
            else:
                mini_batch = new_model.generate_all_ones_embedding(1).float().to(self.device)

        if self.if_cuda_avaiable():
            torch.cuda.synchronize()
        return mini_batch

    # ------------------------------------------------------------------------------ reading a mini-batch
    def _retrieve_data(self, model_acquire: ModelAcquireData):
        """
        :return: the mini-batch (a tensor for images, {'id', 'value', 'y'} for tabular data), its labels,
                 the seconds of reading it, and the seconds of turning the rows into tensors
        """
        if self.dataset_name in [Config.c10, Config.c100, Config.imgNet]:
            if self.train_loader is None:
                raise ValueError(f"self.train_loader is None for {self.dataset_name}")
            begin = time.time()
            mini_batch, mini_batch_targets = image_loader.get_mini_batch(self.train_loader)
            mini_batch = mini_batch.to(self.device)
            mini_batch_targets = mini_batch_targets.to(self.device)
            if self.if_cuda_avaiable():
                torch.cuda.synchronize()
            return mini_batch, mini_batch_targets, time.time() - begin, 0

        if self.dataset_name not in [Config.Criteo, Config.Frappe, Config.UCIDataset]:
            raise ValueError(f"unknown dataset: {self.dataset_name}")

        if self.train_loader is None:
            if self.data_source == "sql":
                batch, time_usage = self._retrieve_from_db_sql(model_acquire.batch_size)
                data_tensor, y_tensor, process_time = self._tensors_of_sql_rows(batch)
                return data_tensor, y_tensor, time_usage, process_time
            if self.data_source == "spi":
                batch, time_usage = model_acquire.spi_mini_batch, model_acquire.spi_seconds
                begin = time.time()
                id_tensor = torch.LongTensor(batch[:, 1::2]).to(self.device)
                value_tensor = torch.FloatTensor(batch[:, 2::2]).to(self.device)
                y_tensor = torch.FloatTensor(batch[:, 0:1]).to(self.device)
                data_tensor = {'id': id_tensor, 'value': value_tensor, 'y': y_tensor}
                return data_tensor, y_tensor, time_usage + time.time() - begin, 0
            raise ValueError(f"unknown data source: {self.data_source}")

        # a data loader: the first mini-batch, kept for all models
        if self.cached_mini_batch is None and self.cached_mini_batch_target is None:
            begin = time.time()
            batch = iter(self.train_loader).__next__()
            target = batch['y'].type(torch.LongTensor).to(self.device)
            batch['id'] = batch['id'].to(self.device)
            batch['value'] = batch['value'].to(self.device)
            if self.if_cuda_avaiable():
                torch.cuda.synchronize()
            time_usage = time.time() - begin
            self.cached_mini_batch = batch
            self.cached_mini_batch_target = target
            return batch, target, time_usage, 0
        return self.cached_mini_batch, self.cached_mini_batch_target, 0, 0

    def _connect_to_db(self):
        try:
            self.conn = psycopg2.connect(
                dbname=self.database.name,
                user=self.database.user,
                host=self.database.host,
                port=self.database.port
            )
        except Exception as e:
            print(f"Error connecting to the database: {e}")

    def _retrieve_from_db_sql(self, batch_size: int) -> (list, float):
        """The next `batch_size` rows of the training table, and the seconds of the query."""
        begin_time = time.time()
        if self.conn is None or self.conn.closed:
            self._connect_to_db()

        cur = self.conn.cursor()

        # same query as benchmark_filtering_latency_in_db: without ORDER BY, PostgreSQL may scan the whole table
        # and return other rows than the in-database version reads
        cur.execute(f"SELECT * FROM {self.dataset_name}_train WHERE id > {self.last_id} ORDER BY id ASC LIMIT {batch_size};")
        rows = cur.fetchall()

        if self.last_id <= 80000:
            self.last_id = max(row[0] for row in rows)  # the id is the first column
        else:
            self.last_id = 0  # start over from the first row

        time_usage = time.time() - begin_time
        return rows, time_usage

    def _tensors_of_sql_rows(self, queryed_rows: List[Tuple]):
        """
        :param queryed_rows: rows as the table stores them: (id, label, 'feature id:value', 'feature id:value', ...)
        :return: {'id', 'value', 'y'} as tensors on the device, the labels, and the seconds this took
        """

        def decode_libsvm(columns):
            map_func = lambda pair: (int(pair[0]), float(pair[1]))
            # column 0 is the row id, column 1 the label
            id, value = zip(*map(lambda col: map_func(col.split(':')), columns[2:]))
            sample = {'id': list(id),
                      'value': list(value),
                      'y': int(columns[1])}
            return sample

        def pre_processing(mini_batch_data: List[Tuple]):
            sample_lines = len(mini_batch_data)
            feat_id = []
            feat_value = []
            y = []

            for i in range(sample_lines):
                row_value = mini_batch_data[i]
                sample = decode_libsvm(list(row_value))
                feat_id.append(sample['id'])
                feat_value.append(sample['value'])
                y.append(sample['y'])
            return {'id': feat_id, 'value': feat_value, 'y': y}

        begin = time.time()
        batch = pre_processing(queryed_rows)
        id_tensor = torch.LongTensor(batch['id']).to(self.device)
        value_tensor = torch.FloatTensor(batch['value']).to(self.device)
        y_tensor = torch.FloatTensor(batch['y']).to(self.device)
        data_tensor = {'id': id_tensor, 'value': value_tensor, 'y': y_tensor}
        if self.if_cuda_avaiable():
            torch.cuda.synchronize()
        duration = time.time() - begin
        return data_tensor, y_tensor, duration
