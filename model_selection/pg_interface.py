"""The Python side of the PostgreSQL extension (pg_extension).

The extension embeds this file and calls its functions from the database functions (UDFs). Every function
decorated with exception_catcher is called as f(task) with the task as a JSON string, and answers with a JSON
string. The task names the dataset ("dataset") and the configuration file ("config_file"); the other keys are
listed at each function. The Python interpreter lives as long as the database session, so module-level state
(the parameters that were read, the state of a filtering run) is still there when the next call arrives.

    whole selection, in the database        model_selection, model_selection_workloads
    filtering in the database, refinement
    in the refinement service               model_selection_trails, model_selection_trails_workloads
    one step at a time                      profiling_filtering_phase, profiling_refinement_phase, coordinator,
                                            filtering_phase
    Figure 11                               in_db_filtering_begin, in_db_filtering_score, in_db_filtering_end
"""
import calendar
import json
import os
import time
import traceback
from typing import List, Dict

import numpy as np
import orjson
import requests
import torch
from torch.utils.data import Dataset, DataLoader

from src.config import TrailsConfig, load_config

_CONFIGS = {}  # (configuration file, dataset) -> the parameters; a file is read once per session and dataset


def config_of(config_file: str, dataset: str) -> TrailsConfig:
    """The parameters of a configuration file, for a dataset. The file is read at the first call.
    Every call gets the same object: the functions below read it and do not change it."""
    if (config_file, dataset) not in _CONFIGS:
        cfg = load_config(config_file, dataset)
        # the logger and the benchmark data read these when they are first imported
        os.environ.setdefault("base_dir", cfg.base_dir)
        os.environ.setdefault("log_logger_folder_name", cfg.log_folder)
        os.environ.setdefault("log_file_name", cfg.log_name + "_" + str(calendar.timegm(time.gmtime())) + ".log")
        _CONFIGS[(config_file, dataset)] = cfg
    return _CONFIGS[(config_file, dataset)]


def exception_catcher(func):
    """func(params: dict, cfg: TrailsConfig, *payload) becomes callable from Rust as wrapper(json_string, *payload).
    An exception is answered as {"Errored": traceback} instead of being raised into the database."""

    def wrapper(encoded_str: str, *payload):
        try:
            params = json.loads(encoded_str)
            return func(params, config_of(params["config_file"], params["dataset"]), *payload)
        except Exception:
            return orjson.dumps({"Errored": traceback.format_exc()}).decode('utf-8')

    return wrapper


class LibsvmDataset(Dataset):
    """The rows the database passes to a function, as a dataset. A row is a dictionary of its columns:
    every feature column holds 'feature id:value', and the last column holds the label."""

    @staticmethod
    def decode_libsvm(columns):
        map_func = lambda pair: (int(pair[0]), float(pair[1]))
        id, value = zip(*map(lambda col: map_func(col.split(':')), columns[:-1]))
        sample = {'id': torch.LongTensor(id),
                  'value': torch.FloatTensor(value),
                  'y': float(columns[-1])}
        return sample

    @staticmethod
    def pre_processing(mini_batch_data: List[Dict]):
        sample_lines = len(mini_batch_data)
        nfields = len(mini_batch_data[0].keys()) - 1
        feat_id = torch.LongTensor(sample_lines, nfields)
        feat_value = torch.FloatTensor(sample_lines, nfields)
        y = torch.FloatTensor(sample_lines)

        for i in range(sample_lines):
            row_value = mini_batch_data[i].values()
            sample = LibsvmDataset.decode_libsvm(list(row_value))
            feat_id[i] = sample['id']
            feat_value[i] = sample['value']
            y[i] = sample['y']
        return feat_id, feat_value, y, sample_lines

    def __init__(self, mini_batch_data: List[Dict]):
        self.feat_id, self.feat_value, self.y, self.nsamples = \
            LibsvmDataset.pre_processing(mini_batch_data)

    def __len__(self):
        return self.nsamples

    def __getitem__(self, idx):
        return {'id': self.feat_id[idx],
                'value': self.feat_value[idx],
                'y': self.y[idx]}


def answer(best_arch, best_arch_performance, profiling_seconds: float, search_seconds: float,
           training_seconds: float, budget: float = None) -> str:
    """
    What a model selection answers, also written to the log. The three times are reported apart:
    profiling_seconds: measuring how long it takes to score one model and to train one for an epoch. The coordinator
        needs both to plan the budget, so this comes before the budget. 0 when N and K are given.
    search_seconds: the filtering phase and the refinement phase. This is what the time budget plans and limits.
    training_seconds: training the selected model after the search; the budget does not cover it.
        It is 0 unless a single model reached the refinement phase (RunModelSelection._refine).
    """
    from src.logger import logger
    logger.info(f"5. [trails] Selected model: {best_arch}, validation AUC {best_arch_performance:.4f}")
    logger.info(f"5. [trails] Time: profiling {profiling_seconds:.2f} s, search {search_seconds:.2f} s" +
                (f" (time budget {budget:g} s)" if budget else "") +
                f", training of the selected model {training_seconds:.2f} s")
    return orjson.dumps(
        {"best_arch": best_arch,
         "best_arch_performance": round(best_arch_performance, 4),
         "profiling_seconds": round(profiling_seconds, 2),
         "search_seconds": round(search_seconds, 2),
         "training_seconds": round(training_seconds, 2)}).decode('utf-8')


def generate_dataloader(mini_batch_data: List[Dict], cfg: TrailsConfig) -> DataLoader:
    """A data loader over the rows the database passed, in batches of cfg.loader.batch_size."""
    from src.logger import logger
    logger.info(f"Begin to preprocessing dataset")
    begin_time = time.time()
    dataloader = DataLoader(LibsvmDataset(mini_batch_data),
                            batch_size=cfg.loader.batch_size,
                            shuffle=True)
    logger.info(f"Preprocessing dataset Done ! time_usage = {time.time() - begin_time}")
    return dataloader


@exception_catcher
def model_selection(params: dict, cfg: TrailsConfig):
    """
    Model selection under a time budget, all of it inside the database.
    :param params: budget: seconds; mini_batch: the rows to score and train on; valid_batch: the rows to validate on
    :return: see answer
    """
    from src.logger import logger
    logger.info(f"begin run model_selection on UDF runtime with CPU only")

    begin = time.time()

    budget = float(params["budget"])

    from src.model_selection import RunModelSelection

    # the rows to score and train on, and the rows to validate the trained models on
    train_loader = generate_dataloader(mini_batch_data=json.loads(params["mini_batch"]), cfg=cfg)
    valid_loader = generate_dataloader(mini_batch_data=json.loads(params["valid_batch"]), cfg=cfg)
    data_loader = [train_loader, valid_loader, valid_loader]

    logger.info(f"[end2end model_selection] Done with dataloader generation, time usage = " + str(time.time() - begin))

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    best_arch, best_arch_performance, profiling_seconds, search_seconds, training_seconds = \
        rms.select_model_online(budget=budget, data_loader=data_loader)

    return answer(best_arch, best_arch_performance, profiling_seconds, search_seconds, training_seconds, budget)


@exception_catcher
def profiling_filtering_phase(params: dict, cfg: TrailsConfig):
    """
    :param params: mini_batch: rows to score a model on
    :return: {"time": seconds to score one model}
    """
    from src.logger import logger
    logger.info(f"begin run profiling_filtering_phase CPU only")

    mini_batch_m = params["mini_batch"]

    from src.model_selection import RunModelSelection

    logger.info(f"begin run filtering phase at {os.getcwd()}, with {mini_batch_m}")

    mini_batch_data = json.loads(mini_batch_m)
    dataloader = generate_dataloader(mini_batch_data=mini_batch_data, cfg=cfg)
    data_loader = [dataloader, dataloader, dataloader]

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    score_time_per_model = rms.profile_filtering(data_loader=data_loader)

    return orjson.dumps({"time": score_time_per_model}).decode('utf-8')


@exception_catcher
def profiling_refinement_phase(params: dict, cfg: TrailsConfig):
    """
    :param params: mini_batch: rows to train a model on
    :return: {"time": seconds to train one model for an epoch}
    """
    from src.logger import logger
    logger.info(f"begin run profiling_refinement_phase CPU only")

    mini_batch_m = params["mini_batch"]

    from src.model_selection import RunModelSelection

    mini_batch_data = json.loads(mini_batch_m)

    dataloader = generate_dataloader(mini_batch_data=mini_batch_data, cfg=cfg)
    data_loader = [dataloader, dataloader, dataloader]

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    train_time_per_epoch = rms.profile_refinement(data_loader=data_loader)

    return orjson.dumps({"time": train_time_per_epoch}).decode('utf-8')


@exception_catcher
def coordinator(params: dict, cfg: TrailsConfig):
    """
    Plans a time budget.
    :param params: budget: seconds; score_time_per_model, train_time_per_epoch: what the two profiling functions
                   answered; only_filtering: "true" to give the whole budget to the filtering phase
    :return: {"k": models to train, "u": epochs per model in the first round, "n": models to score}
    """
    from src.logger import logger

    logger.info(f"begin run coordinator")

    budget = float(params["budget"])
    score_time_per_model = float(params["score_time_per_model"])
    train_time_per_epoch = float(params["train_time_per_epoch"])
    only_filtering = True if params["only_filtering"].lower() == "true" else False

    from src.model_selection import RunModelSelection

    logger.info(f"coordinator params: budget={budget}, "
                f"score_time_per_model={score_time_per_model}, "
                f"train_time_per_epoch={train_time_per_epoch}, "
                f"only_filtering={only_filtering}")

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    K, U, N = rms.coordination(
        budget=budget,
        score_time_per_model=score_time_per_model,
        train_time_per_epoch=train_time_per_epoch,
        only_filtering=only_filtering)

    logger.info(f"coordinator done with K, U, N with {K, U, N}")

    return orjson.dumps(
        {"k": K, "u": U, "n": N}).decode('utf-8')


@exception_catcher
def filtering_phase(params: dict, cfg: TrailsConfig):
    """
    The filtering phase alone, with the scores looked up in the benchmark (is_simulate of the config file).
    :param params: n: models to score; k: models to return
    :return: {"k_models": the ids of the k best models, the best one last}
    """
    from src.logger import logger
    logger.info(f"begin run filtering_phase CPU only")

    n = int(params["n"])
    k = int(params["k"])

    from src.model_selection import RunModelSelection

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    k_models = rms.filtering_phase(N=n, K=k)

    return orjson.dumps({"k_models": k_models}).decode('utf-8')


@exception_catcher
def model_selection_workloads(params: dict, cfg: TrailsConfig):
    """
    Model selection with N and K given instead of a time budget, all of it inside the database: score N models,
    train the best K. For measuring how long a given workload takes.
    :param params: n, k; mini_batch: the rows to score and train on; valid_batch: the rows to validate on
    :return: see answer
    """

    n = int(params["n"])
    k = int(params["k"])

    from src.logger import logger
    logger.info(f"begin run model_selection_workloads on CPU only, explore N={n} and K={k}")

    from src.model_selection import RunModelSelection

    # the rows to score and train on, and the rows to validate the trained models on
    train_loader = generate_dataloader(mini_batch_data=json.loads(params["mini_batch"]), cfg=cfg)
    valid_loader = generate_dataloader(mini_batch_data=json.loads(params["valid_batch"]), cfg=cfg)
    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    begin_time = time.time()
    k_models = rms.filtering_phase(N=n, K=k, train_loader=train_loader)
    best_arch, best_arch_performance, _, _ = rms.refinement_phase(
        U=1,
        k_models=k_models,
        train_loader=train_loader,
        valid_loader=valid_loader)

    # N and K are given: nothing to profile
    return answer(best_arch, best_arch_performance,
                  0.0, time.time() - begin_time - rms.training_seconds, rms.training_seconds)


def start_cache_service(cfg: TrailsConfig, columns: List[str]):
    """Asks the cache service (cache_service/cache_service.py) to read the training and the validation table of
    the dataset of the config file, <dataset>_train and <dataset>_valid, in batches of the training batch size.
    The rows of a mini-batch have the label as their last column; the cache service wants it first."""
    columns = columns[-1:] + columns[:-1]
    for name_space in ("train", "valid"):
        answer = requests.post(cfg.services.cache_url,
                               json={'columns': columns, 'name_space': name_space,
                                     'table_name': f"{cfg.dataset}_{name_space}", "batch_size": cfg.loader.batch_size})
        answer.raise_for_status()


def run_refinement_service(cfg: TrailsConfig, k_models: list, config_file: str) -> dict:
    """Has the refinement service (refinement_service.py) train the K models on the data of the cache service.
    Answers best_arch, best_arch_performance and training_seconds (see answer)."""
    answer = requests.post(cfg.services.refinement_url,
                           json={'u': 1, 'k_models': k_models, "dataset_name": cfg.dataset, "config_file": config_file})
    answer.raise_for_status()
    return answer.json()


@exception_catcher
def model_selection_trails(params: dict, cfg: TrailsConfig):
    """
    Model selection under a time budget: the filtering phase inside the database, the refinement phase in the
    refinement service, which reads its data through the cache service.
    :param params: budget: seconds; mini_batch: the rows to score on
    :return: see answer
    """
    from src.logger import logger
    logger.info(f"begin run model_selection_trails CPU  + GPU")

    mini_batch_data = json.loads(params["mini_batch"])
    budget = float(params["budget"])

    # 1. launch cache service
    start_cache_service(cfg, columns=list(mini_batch_data[0].keys()))

    from src.model_selection import RunModelSelection

    # 2. profiling & coordination
    dataloader = generate_dataloader(mini_batch_data=mini_batch_data, cfg=cfg)
    data_loader = [dataloader, dataloader, dataloader]
    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)

    begin_time = time.time()
    score_time_per_model = rms.profile_filtering(data_loader)
    train_time_per_epoch = rms.profile_refinement(data_loader)
    profiling_seconds = time.time() - begin_time
    begin_time = time.time()
    K, U, N = rms.coordination(budget, score_time_per_model, train_time_per_epoch, False)

    # 3. filtering
    k_models = rms.filtering_phase(N, K, train_loader=data_loader[0])

    # 4. refinement
    response = run_refinement_service(cfg, k_models, params["config_file"])

    return answer(response["best_arch"], response["best_arch_performance"], profiling_seconds,
                  time.time() - begin_time - response["training_seconds"], response["training_seconds"], budget)


@exception_catcher
def model_selection_trails_workloads(params: dict, cfg: TrailsConfig):
    """
    As model_selection_trails, with N and K given instead of a time budget.
    :param params: n, k; mini_batch: the rows to score on
    :return: see answer
    """

    mini_batch_data = json.loads(params["mini_batch"])
    n = int(params["n"])
    k = int(params["k"])

    # 1. launch cache service, for both train and valid.
    start_cache_service(cfg, columns=list(mini_batch_data[0].keys()))

    from src.logger import logger
    logger.info(f"begin run model_selection_trails_workloads CPU + GPU, explore N={n} and K={k}")

    from src.model_selection import RunModelSelection

    # 2. filtering
    dataloader = generate_dataloader(mini_batch_data=mini_batch_data, cfg=cfg)
    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
    begin_time = time.time()
    k_models = rms.filtering_phase(N=n, K=k, train_loader=dataloader)

    # 3. refinement
    response = run_refinement_service(cfg, k_models, params["config_file"])

    # N and K are given: nothing to profile
    return answer(response["best_arch"], response["best_arch_performance"],
                  0.0, time.time() - begin_time - response["training_seconds"], response["training_seconds"])


# ---------------------------------------------------------------- filtering phase inside the database (Figure 11)
# benchmark_filtering_latency_in_db (pg_extension/src/bindings/ms.rs) reads one batch of rows per model
# through SPI and calls in_db_filtering_begin once, in_db_filtering_score for every model, in_db_filtering_end once.
_filtering = None  # the run in progress: search space, evaluator, sampler, scores so far


@exception_catcher
def in_db_filtering_begin(params: dict, cfg: TrailsConfig):
    """A new run. What it builds stays in the session for the calls that score the models: the search space,
    the sampler, and the evaluator with its embedding cache and its record of times."""
    global _filtering
    from src.filtering.search.sequence import SequenceSampler
    from src.filtering.evaluator import FilteringEvaluator
    from src.search_space.init_search_space import init_search_space

    search_space_ins = init_search_space(cfg)
    evaluator = FilteringEvaluator(device=cfg.device,
                                   num_label=cfg.data.num_labels,
                                   dataset_name=cfg.dataset,
                                   search_space_ins=search_space_ins,
                                   train_loader=None,
                                   is_simulate=False,
                                   metrics=cfg.filtering.tfmem,
                                   enable_cache=cfg.filtering.embedding_cache,
                                   data_source="spi")
    _filtering = {"search_space": search_space_ins, "evaluator": evaluator,
                  "sampler": SequenceSampler(search_space_ins), "scores": {}}
    return orjson.dumps({"Done": 1}).decode('utf-8')


@exception_catcher
def in_db_filtering_score(params: dict, cfg: TrailsConfig, batch: bytearray):
    """
    Scores the next model of the run on one batch.
    :param params: rows: rows in the batch; spi_seconds: what reading and decoding them took in Rust
    :param batch: the rows as float32, one row per sample: label, then feature id and value of every column.
                  (Feature ids travel as float32, which is exact up to 16,777,216.)
    """
    from src.common.structure import ModelAcquireData
    begin = time.time()
    rows = int(params["rows"])
    mini_batch = np.frombuffer(batch, dtype=np.float32).reshape(rows, -1)
    search_space_ins, evaluator = _filtering["search_space"], _filtering["evaluator"]

    arch_id, arch_micro = _filtering["sampler"].sample_next_arch()
    model_acquire_data = ModelAcquireData(model_id=str(arch_id),
                                          model_encoding=search_space_ins.serialize_model_encoding(arch_micro),
                                          spi_seconds=float(params["spi_seconds"]) + time.time() - begin,
                                          spi_mini_batch=mini_batch,
                                          batch_size=rows)
    model_score = evaluator.evaluate(model_acquire_data)
    _filtering["scores"][arch_id] = model_score
    return orjson.dumps({"arch_id": arch_id, "score": model_score}).decode('utf-8')


@exception_catcher
def in_db_filtering_end(params: dict, cfg: TrailsConfig):
    """Writes the scores and the times of the run to <result_dir>/score_<...>.json and time_score_<...>.json,
    the files that the run outside the database writes (experiments/fig11.py outside)."""
    from src.utils.io_tools import write_json
    name = f"{cfg.search_space}_{cfg.dataset}_batch_size_{params['rows']}_{cfg.device}_{cfg.filtering.tfmem}.json"
    write_json(f"{cfg.result_dir}/score_{name}", _filtering["scores"])
    write_json(f"{cfg.result_dir}/time_score_{name}", _filtering["evaluator"].summarise_time_usage())
    return orjson.dumps({"Write to": f"{cfg.result_dir}/time_score_{name}"}).decode('utf-8')


@exception_catcher
def measure_call_overheads(params: dict, cfg: TrailsConfig):
    """Does nothing: the time of this call is the cost of calling Python from the database."""
    return orjson.dumps({"Done": 1}).decode('utf-8')

