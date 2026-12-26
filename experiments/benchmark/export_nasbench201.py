"""Export NAS-Bench-201 from the public NATS-Bench release (topology search space) to the files of the benchmark
(src/benchmark/store.py): <base_dir>/benchmark/trained/nasbench201_<dataset>.npz for the four datasets, and
<base_dir>/benchmark/architectures/nasbench201.npz.

Needs `pip install nats_bench` and the release folder NATS-tss-v1_0-3ffb9-simple in $TORCH_HOME.

    python experiments/benchmark/export_nasbench201.py
"""
import os
import sys

import numpy as np
from nats_bench import create

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

MODELS = 15625
DATASETS = ['cifar10', 'cifar10-valid', 'cifar100', 'ImageNet16-120']


# the split each dataset is evaluated on, as NATS-Bench names it:
#   cifar10         trained on train + valid, evaluated on test
#   cifar10-valid   trained on train, evaluated on valid
#   cifar100, ImageNet16-120   trained on train, evaluated on valid + test
SPLIT = {"cifar10": "test", "cifar10-valid": "valid", "cifar100": "valtest", "ImageNet16-120": "valtest"}


def accuracy_and_seconds(index: int, dataset: str, epoch: int, schedule: str) -> tuple:
    """Of model `index` after `epoch` + 1 epochs of the schedule ("200" or "12" epochs in all), averaged over
    its trials: the accuracy on the split of the dataset, and the seconds of training plus one evaluation."""
    info = api.get_more_info(index, dataset, iepoch=epoch, hp=schedule, is_random=False)
    split = SPLIT[dataset]
    return info[f"{split}-accuracy"], info["train-all-time"] + info[f"{split}-per-time"]


def export():
    from src.benchmark.store import TrainedTable, save_architectures
    model_ids = [str(arch_id) for arch_id in range(MODELS)]
    for dataset in DATASETS:
        # each model was trained with two schedules: 200 epochs (test_accuracy, time) and 12 epochs (..._hp12)
        fields = {"test_accuracy": np.full((MODELS, 200), np.nan), "time": np.full((MODELS, 200), np.nan),
                  "test_accuracy_hp12": np.full((MODELS, 12), np.nan), "time_hp12": np.full((MODELS, 12), np.nan)}
        for arch_id in range(MODELS):
            for epoch_num, suffix in ((200, ""), (12, "_hp12")):
                for each_epoch in range(epoch_num):
                    test_acc, time_usage = accuracy_and_seconds(arch_id, dataset, each_epoch, str(epoch_num))
                    fields["test_accuracy" + suffix][arch_id, each_epoch] = test_acc
                    fields["time" + suffix][arch_id, each_epoch] = time_usage
        print(TrainedTable(model_ids, np.arange(1, 201), **fields).save("nasbench201", dataset))
    # the cell of each model as text, at the position of its number
    print(save_architectures("nasbench201", [api.arch(arch_id) for arch_id in range(MODELS)]))


if __name__ == "__main__":
    os.environ.setdefault("base_dir", "../exp_data")
    api = create(None, "tss", fast_mode=True, verbose=False)
    export()
