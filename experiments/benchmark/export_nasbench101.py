"""Export NAS-Bench-101 (CIFAR-10; results after 4, 12, 36 and 108 epochs) from the public file
nasbench_full.tfrecord, expected in <base_dir>/data/, to the file of the benchmark
<base_dir>/benchmark/trained/nasbench101_cifar10.npz (src/benchmark/store.py).
The number of a model is its position in the public file.

    python experiments/benchmark/export_nasbench101.py
"""
import os

import numpy as np
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)

from src.third_party.sp101_lib import nb101_api

EPOCHS = [4, 12, 36, 108]


def _get_spec(api, arch_hash: str):
    matrix = api.fixed_statistics[arch_hash]['module_adjacency']
    operations = api.fixed_statistics[arch_hash]['module_operations']
    spec = nb101_api.ModelSpec(matrix, operations)
    return spec


def query_api(api, arch_hash, epoch_num):
    res = api.query(_get_spec(api, arch_hash), epochs=epoch_num)
    static = {
        "architecture_id": arch_hash,
        "trainable_parameters": res["trainable_parameters"],
        "time_usage": res["training_time"],
        "train_accuracy": res["train_accuracy"],
        "validation_accuracy": res["validation_accuracy"],
        "test_accuracy": res["test_accuracy"],
    }
    return static


def export(api_used):
    from src.benchmark.store import TrainedTable
    hashes = list(api_used.hash_iterator())
    fields = {name: np.full((len(hashes), len(EPOCHS)), np.nan)
              for name in ("test_accuracy", "validation_accuracy", "train_accuracy", "time")}
    parameters = np.zeros(len(hashes), dtype=np.int64)
    for row, arch_hash in enumerate(hashes):
        for column, epoch in enumerate(EPOCHS):
            info = query_api(api_used, arch_hash, epoch)
            fields["test_accuracy"][row, column] = info["test_accuracy"]
            fields["validation_accuracy"][row, column] = info["validation_accuracy"]
            fields["train_accuracy"][row, column] = info["train_accuracy"]
            fields["time"][row, column] = info["time_usage"]
        parameters[row] = info["trainable_parameters"]
    table = TrainedTable([str(row) for row in range(len(hashes))], np.array(EPOCHS),
                         trainable_parameters=parameters, architecture_hash=np.array(hashes), **fields)
    print(table.save("nasbench101", "cifar10"))


if __name__ == "__main__":
    os.environ.setdefault("base_dir", "../exp_data")
    export(nb101_api.NASBench(os.path.join(os.environ["base_dir"], "data/nasbench_full.tfrecord")))
