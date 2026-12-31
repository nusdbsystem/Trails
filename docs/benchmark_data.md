# Benchmark data of TRAILS

This file describes the files of `exp_data/benchmark/`.

The inputs of every experiment that works by looking results up: each model of a search space was
scored once with the training-free metrics and trained once, and the results were stored.
Everything else (search runs, figures) is computed from these files by the scripts of the repository;
the search runs of the filtering phase are kept in `filter_traces/` because many experiments read them.

The files `mlp_sp_*` of `scores/` and `trained/` are
[NAS-Bench-Tabular](https://github.com/NLGithubWP/NAS-Bench-Tabular), which has a repository and an archive of its own.

All files are NumPy archives. `src/benchmark/store.py` reads and writes them; without the repository:

```python
import numpy as np
f = np.load("trained/mlp_sp_frappe.npz")
f["model_id"][0], f["valid_auc"][0, 13]      # first model, validation AUC after 14 epochs
```

A file is named `<search space>_<dataset>.npz`. Numbers are 64-bit floats, exactly as measured.

## `scores/` — training-free metrics

| Array | Shape | Content |
|---|---|---|
| `model_id` | [models] | text; an MLP is named by its four layer widths (`8-8-24-32`), an image model by its number in the benchmark |
| `metric` | [metrics] | name of each column: `synflow`, `nas_wot`, `snip`, `grasp`, `fisher`, `grad_norm`, `grad_plain`, `ntk_trace`, `ntk_trace_approx`, `ntk_cond_num`, `weight_norm` (and `jacob_conv` in the NAS-Bench-101 file) |
| `score` | [models, metrics] | the score |
| `stored` | [models, metrics] | false where a model has no score for a metric; `score` is 0 there |

A score of -1e8 means that the metric could not be computed for the model.
JacFlow is not stored: it is computed from `synflow` and `nas_wot` (`src/filtering/jacflow.py`).

| File | Models | With SynFlow and NASWOT |
|---|---|---|
| `mlp_sp_frappe.npz` | 160,000 | 160,000 |
| `mlp_sp_uci_diabetes.npz` | 160,000 | 160,000 |
| `mlp_sp_criteo.npz` | 10,000 | 10,000 |
| `nasbench201_cifar10.npz` | 15,625 | 15,625 |
| `nasbench201_cifar100.npz` | 15,354 | 15,000 |
| `nasbench201_ImageNet16-120.npz` | 15,354 | 15,000 |
| `nasbench101_cifar10.npz` | 15,625 of the 423,624 models | 15,625 |

On CIFAR-100 and ImageNet16-120, 625 of the 15,625 models of NAS-Bench-201 have no SynFlow and NASWOT score.
Of the 15,354 rows of these two files, 354 hold no score at all (`stored` is false in every column).

The tabular scores are produced by `experiments/benchmark/score_models.py`
(`experiments/benchmark/score_models.sh <dataset>`): Xavier initialisation; SynFlow on one row of ones,
model without batch normalisation; NASWOT on the first 32 training rows, model with batch normalisation.

## `trained/` — result of training each model

| Array | Shape | Content |
|---|---|---|
| `model_id` | [models] | as above |
| `epoch` | [epochs] | number of epochs trained at each column |
| `time` | [models, epochs] | seconds from the start of training to the end of that epoch |
| others | [models, epochs] | see below |

| File | Models | Epochs | Other arrays |
|---|---|---|---|
| `mlp_sp_frappe.npz` | 160,000 | 1 … 20 | `valid_auc`, `train_auc`, `valid_loss`, `train_loss` |
| `mlp_sp_uci_diabetes.npz` | 160,000 | 1 … 40 | the same |
| `mlp_sp_criteo.npz` | 10,000 | 1 … 10 | the same |
| `nasbench201_<dataset>.npz` | 15,625 | 1 … 200 | `test_accuracy`; and `test_accuracy_hp12`, `time_hp12` [models, 12] for the 12-epoch schedule |
| `nasbench101_cifar10.npz` | 423,624 | 4, 12, 36, 108 | `test_accuracy`, `validation_accuracy`, `train_accuracy`; `trainable_parameters`, `architecture_hash` [models] |

The NAS-Bench-201 datasets are `cifar10`, `cifar10-valid`, `cifar100` and `ImageNet16-120`; `cifar10-valid` is trained
on the training set only. The image tables are taken from the public NAS-Bench-101 and NAS-Bench-201;
the tabular models were trained by `experiments/benchmark/train_models.py` of the repository.
The paper uses 14 epochs on Frappe, 1 on Diabetes and 10 on Criteo.

## `architectures/` — the architecture of each image model

`nasbench201.npz` holds one array, `architecture` [15,625]: the cell of each NAS-Bench-201 model as text
(`|nor_conv_3x3~0|+|...`), at the position of its number. The search of the filtering phase needs it to go
from a model to its neighbours. Made from the public NATS-Bench release by
`experiments/benchmark/export_nasbench201.py`.

## `filter_traces/` — runs of the filtering phase

Not an input: these files are made from `scores/` by one command and can be made again at any time
(`experiments/benchmark/filter_runs.py`, a few minutes on 16 cores). They are kept because
Figure 8 reads them for every time budget: a search of N models is the first N steps of a run, so each run
is made once.

| Array | Shape | Content |
|---|---|---|
| `model_id` | [runs, steps] | the model scored at each step of the search (regularized evolution guided by JacFlow); a model can come up more than once |
| `score` | [runs, steps] | its JacFlow |
| `time` | [runs, steps] | seconds of scoring from the start of the run to the end of the step |
| `score_rule` | | text: how the score was computed and how the runs were started |

| File | Runs | Steps |
|---|---|---|
| `nasbench201_<dataset>.npz` | 100 | 15,625 |
| `mlp_sp_frappe.npz`, `mlp_sp_uci_diabetes.npz` | 50 | 100,000 |
| `mlp_sp_criteo.npz` | 50 | 10,000 |

Run r starts from `random.seed(r)`. The tabular runs stop at the number of models from which the system
no longer searches but scores the models of the space one by one.

## Where the files come from

They hold the numbers of the first release of the data (JSON files), converted to this format; every value of
every file was compared with its source after writing. The scripts that produce such files from scratch are
listed in `reproduce.md` of the repository (Building the benchmark data from scratch).
