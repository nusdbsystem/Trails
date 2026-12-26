"""KNAS, the training-free baseline of Figure 8 (a-c), on a tabular dataset: 100 random models are scored with
the metric of KNAS, the 5 best are trained (looked up in the benchmark), and the best of them counts.

    python experiments/benchmark/knas.py --dataset frappe --base_dir ../exp_data

Needs the dataset files as tensors (<base_dir>/data/<dataset>/decoded_*.pt, made by
model_selection/src/data/libsvm_to_tensors.py). Prints the seconds used and the validation AUC reached;
the points drawn in Figure 8 are the results of this script at the time of the paper (TABULAR_PANELS in
experiments/fig8.py).
"""
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

from src.config import parse_args

cfg = parse_args()
os.environ.setdefault("log_logger_folder_name", "log_knas")
os.environ.setdefault("log_file_name", f"knas_{cfg.dataset}_{cfg.device}_{int(time.time())}.log")
os.environ.setdefault("base_dir", cfg.base_dir)

from src.common.structure import ModelAcquireData
from src.filtering.search.random_search import RandomSampler
from src.filtering.evaluator import FilteringEvaluator
from src.search_space.init_search_space import init_search_space
from src.data.tabular_loader import libsvm_dataloader
from src.utils.io_tools import write_json, read_json
from src.data import image_loader
from src.common.constant import Config
from src.benchmark.tabular import GTMLP


def generate_data_loader():
    if cfg.dataset in [Config.c10, Config.c100, Config.imgNet]:
        train_loader, val_loader, class_num = image_loader.get_dataloader(
            train_batch_size=cfg.loader.batch_size,
            test_batch_size=cfg.loader.batch_size,
            dataset=cfg.dataset,
            num_workers=1,
            datadir=os.path.join(cfg.base_dir, "data"))
        test_loader = val_loader
    else:
        train_loader, val_loader, test_loader = libsvm_dataloader(
            cfg=cfg,
            data_dir=cfg.dataset_dir,
            nfield=cfg.data.nfield,
            batch_size=cfg.loader.batch_size)
        class_num = cfg.data.num_labels

    return train_loader, val_loader, test_loader, class_num


def setting_of_the_paper(cfg):
    """How the KNAS baseline is run on the three tabular datasets."""
    cfg.filtering.tfmem = "knas"
    cfg.refinement.epoch = cfg.data.epochs
    cfg.is_simulate = True
    cfg.log_folder = "log_ku_tradeoff"
    cfg.space.num_layers = 4
    cfg.loader.batch_size = 1024
    cfg.filtering.models_explore = 100   # as in the paper of KNAS


if __name__ == "__main__":

    output_file = f"{cfg.result_dir}/knas_score_{cfg.search_space}_{cfg.dataset}_batch_size_{cfg.loader.batch_size}_{cfg.device}_{cfg.filtering.tfmem}.json"
    time_output_file = f"{cfg.result_dir}/time_score_{cfg.search_space}_{cfg.dataset}_batch_size_{cfg.loader.batch_size}_{cfg.device}_{cfg.filtering.tfmem}.json"

    setting_of_the_paper(cfg)
    gtapi = GTMLP(cfg.dataset)

    search_space_ins = init_search_space(cfg)
    train_loader, val_loader, test_loader, class_num = generate_data_loader()
    _evaluator = FilteringEvaluator(device=cfg.device,
                             num_label=cfg.data.num_labels,
                             dataset_name=cfg.dataset,
                             search_space_ins=search_space_ins,
                             train_loader=train_loader,
                             is_simulate=False,
                             metrics=cfg.filtering.tfmem,
                             enable_cache=cfg.filtering.embedding_cache)
    explored_n = 0
    score_his = read_json(output_file)

    sampler = RandomSampler(search_space_ins)
    while True:
        arch_id, arch_micro = sampler.sample_next_arch()
        if arch_id is None:
            break
        if arch_id in score_his:
            continue
        if explored_n > cfg.filtering.models_explore:
            break
        # run the model selection
        model_encoding = search_space_ins.serialize_model_encoding(arch_micro)
        model_score = _evaluator.evaluate(ModelAcquireData(model_id=arch_id, model_encoding=model_encoding))
        explored_n += 1
        score_his[arch_id] = model_score
        if explored_n % 50 == 0:
            print(f"Evaluate {explored_n} models")

    write_json(output_file, score_his)
    write_json(time_output_file, score_his)

    score_time = sum(_evaluator.time_usage["track_compute"])
    # now train each model,

    sorted_models = sorted(score_his.items(), key=lambda item: item[1]["knas"])
    # Step 2: Create a new dictionary from the sorted items. We use a dictionary comprehension here.
    models_all = [model_id for model_id, v in sorted_models]
    # we set K=5 following the paper KNAS
    models = models_all[-5:]

    train_time = 0
    global_best = 0
    for ele in models:
        auc, _time = gtapi.get_valid_auc(ele, cfg.refinement.epoch)
        train_time += _time
        if auc > global_best:
            global_best = auc
    print(models_all)
    print(score_time, train_time)
    print("Time-usage", train_time + score_time, "Auc", global_best)
