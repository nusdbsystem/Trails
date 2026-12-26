"""
The stored benchmark data: where each file is, what is in it, and how it is read and written.

Every file is a NumPy archive (.npz) below  <base_dir>/benchmark/ , where <base_dir> is the environment
variable ``base_dir`` (the unpacked ``exp_data`` folder). A file is named after the search space and the
dataset, with the names used everywhere in the code (src/common/constant.py):

    scores/<space>_<dataset>.npz          ScoreTable   scores of the training-free metrics, one row per model
    trained/<space>_<dataset>.npz         TrainedTable result of training each model, one row per model,
                                                       one column per epoch
    filter_traces/<space>_<dataset>.npz   FilterTrace  filtering phase on a benchmark: the model
                                                       scored at each step of each run
    architectures/<space>.npz             (a list)     the architecture of each model of an image search space

Numbers are stored as 64-bit floats, exactly as they were measured. A missing file is an error.
The files are described for readers of the data in docs/benchmark_data.md of the repository.
"""

import os
from typing import Dict, Iterable, List, Tuple, Union

import numpy as np

SCORES = "scores"
TRAINED = "trained"
FILTER_TRACES = "filter_traces"
ARCHITECTURES = "architectures"


def benchmark_dir() -> str:
    base_dir = os.environ.get("base_dir")
    if base_dir is None:
        base_dir = os.getcwd()
    return os.path.join(base_dir, "benchmark")


def file_of(kind: str, space: str, dataset: str) -> str:
    """Path of one benchmark file, e.g. file_of(SCORES, "mlp_sp", "frappe")."""
    return os.path.join(benchmark_dir(), kind, f"{space}_{dataset}.npz")


def read_arrays(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Benchmark file not found: {path}\n"
            f"Set the environment variable 'base_dir' to the unpacked exp_data folder "
            f"(it is now {os.environ.get('base_dir')!r}).")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_arrays(path: str, **arrays) -> None:
    """Write through a temporary file, so that an interrupted run never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def architectures_file(space: str) -> str:
    return os.path.join(benchmark_dir(), ARCHITECTURES, f"{space}.npz")


def load_architectures(space: str) -> List[str]:
    """
    The architecture of every model of an image search space, as the text the benchmark uses for it
    (NAS-Bench-201: "|nor_conv_3x3~0|+|none~0|skip_connect~1|+|..."). The position in the list is the
    model id: architecture number 7 of the list is the model "7" of the score and training tables.
    """
    return read_arrays(architectures_file(space))["architecture"].tolist()


def save_architectures(space: str, architectures: Iterable[str]) -> str:
    path = architectures_file(space)
    write_arrays(path, architecture=np.array([str(ele) for ele in architectures]))
    return path


class ScoreTable:
    """
    Scores of the training-free metrics.

    Arrays in the file
        model_id [models]           text
        metric   [metrics]          text, e.g. "synflow", "nas_wot"
        score    [models, metrics]  float64
        stored   [models, metrics]  bool, False where a model has no score for a metric
    """

    def __init__(self, model_ids: Iterable, metrics: Iterable, score: np.ndarray, stored: np.ndarray = None):
        self.model_ids: List[str] = [str(ele) for ele in model_ids]
        self.metrics: List[str] = [str(ele) for ele in metrics]
        self.score = np.asarray(score, dtype=np.float64).reshape(len(self.model_ids), len(self.metrics))
        self.stored = np.ones(self.score.shape, dtype=bool) if stored is None else np.asarray(stored, dtype=bool)

    @classmethod
    def load(cls, space: str, dataset: str) -> "ScoreTable":
        return cls.load_file(file_of(SCORES, space, dataset))

    @classmethod
    def load_file(cls, path: str) -> "ScoreTable":
        arrays = read_arrays(path)
        return cls(arrays["model_id"].tolist(), arrays["metric"].tolist(), arrays["score"], arrays["stored"])

    @classmethod
    def from_dict(cls, scores: Dict[str, Dict[str, float]]) -> "ScoreTable":
        """From {model_id: {metric: score}}; a score may be a number or its text."""
        model_ids = list(scores.keys())
        metrics = sorted({metric for per_model in scores.values() for metric in per_model})
        column = {metric: i for i, metric in enumerate(metrics)}
        score = np.zeros((len(model_ids), len(metrics)), dtype=np.float64)
        stored = np.zeros(score.shape, dtype=bool)
        for row, model_id in enumerate(model_ids):
            for metric, value in scores[model_id].items():
                score[row, column[metric]] = float(value)
                stored[row, column[metric]] = True
        return cls(model_ids, metrics, score, stored)

    def save(self, space: str, dataset: str) -> str:
        path = file_of(SCORES, space, dataset)
        self.save_file(path)
        return path

    def save_file(self, path: str) -> None:
        write_arrays(path, model_id=np.array(self.model_ids), metric=np.array(self.metrics),
                     score=self.score, stored=self.stored)

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """{model_id: {metric: score}} with the models in the order of the file."""
        complete = bool(self.stored.all())
        result = {}
        for model_id, row, has in zip(self.model_ids, self.score.tolist(), self.stored.tolist()):
            if complete:
                result[model_id] = dict(zip(self.metrics, row))
            else:
                result[model_id] = {m: v for m, v, h in zip(self.metrics, row, has) if h}
        return result

    def column(self, metric: str) -> np.ndarray:
        return self.score[:, self.metrics.index(metric)]


class TrainedTable:
    """
    Result of training every model of a search space on one dataset.

    Arrays in the file
        model_id [models]  text
        epoch    [epochs]  the number of trained epochs each column stands for (1 = after the first epoch)
        any other array    [models, epochs] float64, e.g. "valid_auc", "test_accuracy", "time"
                           or [models] for something that does not change with the epoch
    "time" is the time in seconds from the start of training to the end of that epoch.
    """

    def __init__(self, model_ids: Iterable, epoch: Iterable, **fields: np.ndarray):
        self.model_ids: List[str] = [str(ele) for ele in model_ids]
        self.epoch = np.asarray(epoch)
        self.fields: Dict[str, np.ndarray] = fields
        self.row: Dict[str, int] = {model_id: i for i, model_id in enumerate(self.model_ids)}

    # array of the table -> its name in the trainer's record of one epoch (ModelTrainer.fully_train_arch)
    TRAINER_FIELDS = {"valid_auc": "valid_auc", "train_auc": "train_auc", "valid_loss": "valid_loss",
                      "train_loss": "train_loss", "time": "train_val_total_time"}

    @classmethod
    def load(cls, space: str, dataset: str) -> "TrainedTable":
        return cls.load_file(file_of(TRAINED, space, dataset))

    @classmethod
    def load_file(cls, path: str) -> "TrainedTable":
        arrays = read_arrays(path)
        model_ids = arrays.pop("model_id").tolist()
        epoch = arrays.pop("epoch")
        return cls(model_ids, epoch, **arrays)

    @classmethod
    def from_trainer(cls, records: Dict[str, Dict[int, dict]]) -> "TrainedTable":
        """From {model_id: {epoch, counted from 0: the trainer's record of that epoch}}."""
        model_ids = list(records.keys())
        epochs = max(len(per_model) for per_model in records.values())
        fields = {name: np.full((len(model_ids), epochs), np.nan) for name in cls.TRAINER_FIELDS}
        for row, model_id in enumerate(model_ids):
            for epoch, record in records[model_id].items():
                for name, trainer_name in cls.TRAINER_FIELDS.items():
                    fields[name][row, int(epoch)] = record[trainer_name]
        return cls(model_ids, np.arange(1, epochs + 1), **fields)

    @classmethod
    def concat(cls, tables: List["TrainedTable"]) -> "TrainedTable":
        """One table with the models of all `tables`, which must have the same epochs and the same arrays."""
        first = tables[0]
        for table in tables:
            assert np.array_equal(table.epoch, first.epoch) and set(table.fields) == set(first.fields)
        model_ids = [model_id for table in tables for model_id in table.model_ids]
        assert len(model_ids) == len(set(model_ids)), "a model is in more than one table"
        return cls(model_ids, first.epoch,
                   **{name: np.concatenate([table.fields[name] for table in tables]) for name in first.fields})

    def save(self, space: str, dataset: str) -> str:
        path = file_of(TRAINED, space, dataset)
        self.save_file(path)
        return path

    def save_file(self, path: str) -> None:
        write_arrays(path, model_id=np.array(self.model_ids), epoch=self.epoch, **self.fields)

    def __len__(self) -> int:
        return len(self.model_ids)

    def __getitem__(self, field: str) -> np.ndarray:
        return self.fields[field]

    def value(self, field: str, model_id, column: int) -> float:
        """One number: `field` of `model_id` in the column `column` (columns count from 0)."""
        return float(self.fields[field][self.row[str(model_id)], column])


class FilterTrace:
    """
    Runs of the filtering phase on a benchmark (regularized evolution guided by the score).

    Arrays in the file
        model_id [runs, steps]  the model scored at each step (a model can come up more than once):
                                a number on the image benchmarks, text such as "64-128-32-16" on the tabular one
        score    [runs, steps]  the score that ordered the models in this run
        time     [runs, steps]  seconds from the start of the run to the end of the step
        score_rule              text: how `score` was computed

    The models kept after n steps are the best-scored ones among the first n. A model that comes up
    again counts once, at its first step; of two models with the same score, the one scored later
    ranks higher. This is the order the controller keeps (src/filtering/search/controller.py), so the lists
    need not be stored.
    """

    def __init__(self, model_id: np.ndarray, score: np.ndarray, time: np.ndarray, score_rule: str = ""):
        self.model_id = np.asarray(model_id)
        self.score = np.asarray(score, dtype=np.float64)
        self.time = np.asarray(time, dtype=np.float64)
        self.score_rule = str(score_rule)
        self._order = {}  # run -> first steps of the models of the run, from the lowest score to the highest

    @classmethod
    def load(cls, space: str, dataset: str) -> "FilterTrace":
        return cls.load_file(file_of(FILTER_TRACES, space, dataset))

    @classmethod
    def load_file(cls, path: str) -> "FilterTrace":
        arrays = read_arrays(path)
        return cls(arrays["model_id"], arrays["score"], arrays["time"], str(arrays["score_rule"]))

    def save(self, space: str, dataset: str) -> str:
        path = file_of(FILTER_TRACES, space, dataset)
        self.save_file(path)
        return path

    def save_file(self, path: str) -> None:
        write_arrays(path, model_id=self.model_id, score=self.score, time=self.time,
                     score_rule=np.array(self.score_rule))

    @property
    def runs(self) -> int:
        return self.model_id.shape[0]

    @property
    def steps(self) -> int:
        return self.model_id.shape[1]

    def after(self, run: int, n: int, keep: int = 400) -> Tuple[Union[int, str], list, float]:
        """
        State of run `run` after n steps (n counts from 1):
        the model scored at step n, the `keep` best different models so far (best one last), and the time.
        """
        if not (0 <= run < self.runs and 1 <= n <= self.steps):
            raise IndexError(f"no step {n} of run {run}: the file has {self.runs} runs of {self.steps} steps")
        if run not in self._order:
            # steps at which a model comes up for the first time, from the lowest score to the highest
            first_steps = np.sort(np.unique(self.model_id[run], return_index=True)[1])
            self._order[run] = first_steps[np.argsort(self.score[run][first_steps], kind="stable")]
        order = self._order[run]
        best = order[order < n][-keep:]
        return self.model_id[run, n - 1].item(), self.model_id[run, best].tolist(), float(self.time[run, n - 1])
