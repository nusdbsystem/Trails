"""Score every model of a search space with training-free metrics and store the scores: the offline step
that produces the score tables of the benchmark (exp_data/benchmark/scores/), which Table 2 is computed from.

    bash experiments/benchmark/score_models.sh <dataset>      with the settings of the paper

Scores are written to <result_dir>/score_<space>_<dataset>_batch_size_<n>_<device>.npz, in the format of the
benchmark (src/benchmark/store.py, ScoreTable), every 1,000 models and at the end; an interrupted run continues
from that file. Copy it to <base_dir>/benchmark/scores/<space>_<dataset>.npz to make it the benchmark's score table.

--filtering.tfmem takes one metric, several separated by commas (e.g. synflow,nas_wot, the two parts of JacFlow),
or all_matrix for every metric. The models come in a random but fixed order, so --filtering.models_explore=N scores
a random sample of N models.
"""
import itertools
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

from src.config import IMAGE_DATASETS, parse_args


def first_rows_loader(file_name: str, rows: int, batch_size: int):
    """A shuffled loader over the first `rows` rows of a libsvm file."""
    import torch
    from torch.utils.data import DataLoader
    data = []
    with open(file_name) as f:
        for line in itertools.islice(f, rows):
            columns = line.split()
            pairs = [c.split(":") for c in columns[1:]]
            data.append({"id": torch.LongTensor([int(p[0]) for p in pairs]),
                         "value": torch.FloatTensor([float(p[1]) for p in pairs]),
                         "y": float(columns[0])})
    return DataLoader(data, batch_size=batch_size, shuffle=True)


def train_loader_of(cfg):
    if cfg.dataset in IMAGE_DATASETS:
        from src.data import image_loader
        return image_loader.get_dataloader(train_batch_size=cfg.loader.batch_size, test_batch_size=cfg.loader.batch_size,
                                      dataset=cfg.dataset, num_workers=1, datadir=os.path.join(cfg.base_dir, "data"))[0]
    # Scoring uses a single mini-batch, so the first rows of the training file are enough.
    # (libsvm_dataloader would load the whole data set and needs the files decoded by libsvm_to_tensors.py.)
    return first_rows_loader(os.path.join(cfg.dataset_dir, "train.libsvm"),
                             cfg.loader.max_load if cfg.loader.max_load > 0 else 10000, cfg.loader.batch_size)


if __name__ == "__main__":
    cfg = parse_args()
    os.environ.setdefault("log_logger_folder_name", f"{cfg.log_folder}")
    os.environ.setdefault("log_file_name", f"{cfg.log_name}_{int(time.time())}.log")
    os.environ.setdefault("base_dir", cfg.base_dir)

    from src.common.structure import ModelAcquireData
    from src.filtering.search.sequence import SequenceSampler
    from src.filtering.evaluator import FilteringEvaluator
    from src.logger import logger
    from src.benchmark.store import ScoreTable
    from src.search_space.init_search_space import init_search_space

    search_space = init_search_space(cfg)
    train_loader = train_loader_of(cfg)
    # one evaluator for each metric asked for
    evaluators = [FilteringEvaluator(device=cfg.device,
                                     num_label=cfg.data.num_labels,
                                     dataset_name=cfg.dataset,
                                     search_space_ins=search_space,
                                     train_loader=train_loader,
                                     is_simulate=False,
                                     metrics=metric,
                                     enable_cache=cfg.filtering.embedding_cache)
                  for metric in cfg.filtering.tfmem.split(",")]
    sampler = SequenceSampler(search_space)

    output_file = f"{cfg.result_dir}/score_{cfg.search_space}_{cfg.dataset}_batch_size_{cfg.loader.batch_size}_{cfg.device}.npz"
    result = ScoreTable.load_file(output_file).to_dict() if os.path.exists(output_file) else {}
    print(f"begin to score all, currently we already explored {len(result.keys())}")
    logger.info(f"begin to score all, currently we already explored {len(result.keys())}")
    explored = 0
    while True:
        arch_id, arch_micro = sampler.sample_next_arch()
        if arch_id is None:
            logger.info("Stop exploring, meet None arch id")
            break
        if arch_id in result:
            continue
        if cfg.filtering.models_explore != -1 and explored > cfg.filtering.models_explore:
            logger.info(f"Stop exploring, {explored} > {cfg.filtering.models_explore}")
            break
        model = ModelAcquireData(model_id=arch_id,
                                 model_encoding=search_space.serialize_model_encoding(arch_micro))
        model_score = {}
        for evaluator in evaluators:
            model_score.update(evaluator.evaluate(model))
        explored += 1
        result[arch_id] = model_score

        if explored < 10 or explored % 1000 == 0:
            progress = (f"scored {explored} models in this run, {len(result)} in all; "
                        f"model {arch_id}: {json.dumps(model_score)}")
            print(progress)
            logger.info(progress)
        if explored % 1000 == 0:
            ScoreTable.from_dict(result).save_file(output_file)
    ScoreTable.from_dict(result).save_file(output_file)
