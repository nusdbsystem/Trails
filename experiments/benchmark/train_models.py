"""Train every model of the tabular search space: the offline step that produces the training results of the
benchmark, <base_dir>/benchmark/trained/mlp_sp_<dataset>.npz .

    bash experiments/benchmark/train_models.sh <dataset>                          starts the workers
    python experiments/benchmark/train_models.py --dataset <dataset> --merge      when all workers are done

The models are all combinations of the layer sizes of the search space, in their order: 160,000 on Frappe and
Diabetes, 10,000 on Criteo. Worker i trains every --total_workers-th of them, starting with model i, and writes
its results after every model to <result_dir>/train_baseline_<dataset>_wkid_<i>.npz, in the format of the
benchmark (src/benchmark/store.py, TrainedTable); an interrupted worker continues from its file.
--merge joins the files of the workers into the table of the benchmark, replacing the stored one.

The training reads the dataset files as tensors (<base_dir>/data/<dataset>/decoded_*.pt), which
model_selection/src/data/libsvm_to_tensors.py makes; the shell does that when they are missing.
"""
import glob
import itertools
import json
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

from src import config


def worker_file(cfg, worker_id) -> str:
    return f"{cfg.result_dir}/train_baseline_{cfg.dataset}_wkid_{worker_id}.npz"


def merge(cfg) -> None:
    from src.benchmark.store import TrainedTable
    files = glob.glob(worker_file(cfg, "*"))
    files.sort(key=lambda f: int(re.search(r"_wkid_(\d+)\.npz$", f).group(1)))
    table = TrainedTable.concat([TrainedTable.load_file(f) for f in files])
    print(f"{table.save('mlp_sp', cfg.dataset)}: {len(table)} models x {len(table.epoch)} epochs, from {len(files)} workers")


def train(cfg, worker_id: int, total_workers: int, models_to_train: int) -> None:
    from src.data.tabular_loader import libsvm_dataloader
    from src.refinement.trainer import ModelTrainer
    from src.logger import logger
    from src.benchmark.store import TrainedTable
    from src.search_space.init_search_space import init_search_space

    search_space = init_search_space(cfg)
    search_space.load()
    logger.info(" Loading data....")
    train_loader, val_loader, test_loader = libsvm_dataloader(
        cfg=cfg, data_dir=cfg.dataset_dir, nfield=cfg.data.nfield, batch_size=cfg.loader.batch_size)

    layers = search_space.model_cfg
    every_model = ["-".join(str(size) for size in sizes)
                   for sizes in itertools.product(layers.layer_choices, repeat=layers.num_layers)]
    models = every_model[worker_id::total_workers]
    logger.info(f" ---- this worker has {len(models)} models and trains "
                + ("all of them" if models_to_train == -1 else f"{models_to_train} of them"))

    # the results of this worker; what an earlier, interrupted run of it wrote is kept and not trained again
    result_file = worker_file(cfg, worker_id)
    earlier = [TrainedTable.load_file(result_file)] if os.path.exists(result_file) else []
    visited = set(earlier[0].model_ids) if earlier else set()
    logger.info(f" ---- {len(visited)} models already trained by this worker. ")
    records = {}
    for model_id in models:
        if model_id in visited:
            logger.info(f" ---- model {model_id} already visited")
            continue
        print(f"begin to train {model_id}")
        model = search_space.new_architecture(model_id)
        model.init_embedding(requires_grad=True)
        model.to(cfg.device)
        valid_auc, total_run_time, train_log = ModelTrainer.fully_train_arch(
            model=model,
            use_test_acc=False,
            epoch_num=cfg.refinement.epoch,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg)
        logger.info(f' ----- model id: {model_id}, Val_AUC : {valid_auc} Total running time: {total_run_time}-----')
        logger.info(f" ---- info: {json.dumps({model_id: train_log})}")
        records[model_id] = train_log
        TrainedTable.concat(earlier + [TrainedTable.from_trainer(records)]).save_file(result_file)
        if models_to_train != -1 and len(records) >= models_to_train:
            break


if __name__ == "__main__":
    parser = config.arg_parser(__doc__)
    parser.add_argument('--worker_id', type=int, default=0, help='this worker, counted from 0')
    parser.add_argument('--total_workers', type=int, default=120, help='number of workers the models are split over')
    parser.add_argument('--total_models_per_worker', type=int, default=-1,
                        help='models this worker trains; -1: all of its share')
    parser.add_argument('--merge', action="store_true", help='join the files of the workers and stop')
    cli = parser.parse_args()
    config.seed_everything()
    cfg = config.from_args(cli)

    os.environ.setdefault("log_logger_folder_name", f"{cfg.log_folder}")
    os.environ.setdefault("log_file_name", f"{cfg.log_name}_{cfg.dataset}_wkid_{cli.worker_id}_{int(time.time())}.log")
    os.environ.setdefault("base_dir", cfg.base_dir)

    if cli.merge:
        merge(cfg)
    else:
        train(cfg, cli.worker_id, cli.total_workers, cli.total_models_per_worker)
