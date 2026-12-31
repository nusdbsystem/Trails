# TRAILS: A Database Native Model Selection System

The easiest way to benchmark is to download our Docker image: PostgreSQL with TRAILS is installed in it, the
datasets are loaded, and the benchmark data is inside, so nothing has to be built.

TRAILS selects a deep neural network for a table within a time budget, inside the database. It first scores many
models without training them (filtering phase), then trains the best of them for a few epochs and keeps the
winner (refinement phase); a coordinator divides the time budget between the two phases. The paper is
[Database Native Model Selection: Harnessing Deep Neural Networks in Database Systems](https://doi.org/10.14778/3641204.3641212)
(PVLDB 17(5), 2024).

<p align="center">
  <img src="docs/architecture.png" width="760" alt="The architecture of TRAILS and the eight steps of one model selection">
</p>

The figure shows one call of `model_selection_end2end_gpu` (Section 2): the filtering phase runs in the database
on the CPU, the refinement phase runs in the refinement service, which gets its batches from the cache service.

## 1. Get the Docker image

### Download it (recommended)

Download `trails_docker.tar.gz` (1.1 GB) from the [release page][release], then:

```bash
wget https://github.com/nusdbsystem/Trails/releases/download/v1.0/trails_docker.tar.gz   # or with a browser
docker load < trails_docker.tar.gz                          # gives the image trails:release
docker run -d --name trails --shm-size=8g trails:release
docker exec trails git clone https://github.com/nusdbsystem/Trails.git .    # the code, into /project/Trails
docker exec trails bash docker/db.sh start                        # starts PostgreSQL
docker exec -it trails bash                                 # a shell in /project/Trails, the repository
```

The image contains:

| What | Where in the container |
|---|---|
| Ubuntu 20.04 | |
| PostgreSQL 14.9, with the server on port 28814 and the database `pg_extension` | `/home/postgres/pg14.9`, data in `/home/postgres/pgdata` |
| The TRAILS extension `pg_extension` 0.1.0 (Rust, built with pgrx 0.9.7), installed in that database | |
| Python 3.8 with PyTorch 1.8.1 (CPU) and the other packages of `model_selection/requirements.txt` | `/home/postgres/venv` |
| Frappe and Diabetes, as files and loaded as tables (`frappe_train`, `frappe_valid`, `frappe_test`, `uci_diabetes_train`, ...) | `/project/exp_data/data/` |
| The benchmark data that the figures of the paper are computed from | `/project/exp_data/benchmark/` |

Not in the image: the code of this repository (the `git clone` line above gets the current version, so the
image does not change when the code does), Criteo (15 GB; [`reproduce.md`](reproduce.md) says how to add it) and the Rust compiler
(needed only to change the extension: the image is then built again, see below).

### Or build it yourself

Two downloads go into the folder that will hold the repository: `trails_exp_data.tar.gz` (0.2 GB: the image
benchmarks, Frappe and Diabetes) from the same release page, and `nas_bench_tabular.tar.gz` (0.3 GB: the scores and
training results of the tabular models) from [NAS-Bench-Tabular](https://github.com/NLGithubWP/NAS-Bench-Tabular). Then:

```bash
wget https://github.com/nusdbsystem/Trails/releases/download/v1.0/trails_exp_data.tar.gz
wget https://github.com/NLGithubWP/NAS-Bench-Tabular/releases/download/v1.0/nas_bench_tabular.tar.gz
tar -xzf trails_exp_data.tar.gz                            # gives exp_data/
tar -xzf nas_bench_tabular.tar.gz -C exp_data/benchmark --strip-components=1
git clone https://github.com/nusdbsystem/Trails.git && cd Trails
docker build -t trails:release -f docker/Dockerfile --build-context exp_data=../exp_data .
```

This builds PostgreSQL 14.9, the Python packages and the extension (with Rust 1.74.0 and pgrx 0.9.7) from public
sources, and gives the same image as the download; continue with the `docker run` line above.
[`docker/README.md`](docker/README.md) lists every part, the tables and their index, and where everything is kept.

## 2. Use the system

### In PostgreSQL

```bash
docker exec -it trails psql        # connects to the database pg_extension
```

```sql
-- Plan a time budget. Arguments: the dataset, seconds to score one model, seconds to train one model for one
-- epoch, the time budget in seconds, whether to use the filtering phase only, the configuration file.
-- Returns the number of models to score (n), to train (k), and the epochs each is first trained for (u).
SELECT coordinator('frappe', '0.08244', '168.830156', '800', false, '/project/Trails/model_selection/config/trails.ini');
--  {"k":4,"u":1,"n":400}

-- Select a model for a dataset. Arguments: the dataset (its rows are in the table frappe_train), the columns
-- (the label last), the time budget of the search in seconds, the configuration file.
-- Searches with the filtering phase and the refinement phase, within the time budget.
CALL model_selection_end2end('frappe', ARRAY['col1', 'col2', 'col3', 'col4','col5','col6','col7','col8','col9','col10', 'label'], '10', '/project/Trails/model_selection/config/trails.ini');
--  NOTICE:  model_selection result: {"best_arch":"384-112-512-128","best_arch_performance":0.8192,"profiling_seconds":4.44,"search_seconds":2.6,"training_seconds":41.33}
```

The log of this call shows each step. Its lines that start a step or end one:

![The steps of a model selection in the log](docs/demo_log.png)

- The time budget is a budget for the search, that is, for the filtering phase and the refinement phase. The
  result reports three times apart:
  - `profiling_seconds`: before the search, the system measures how long it takes to score one model and to
    train one for an epoch. The coordinator needs both to plan the budget.
  - `search_seconds`: the filtering phase and the refinement phase. This is the time the budget limits.
  - `training_seconds`: training the selected model after the search. The budget does not cover it.
- When the budget is too small to compare several models by training them, as with the 10 seconds above, the
  coordinator gives all of it to the filtering phase and one model is left. This model is the selected one, and
  the system then trains it for all epochs (`epoch = 20` in `trails.ini`): this is `training_seconds`, and it is why the call
  above takes one to two minutes. With a larger budget several models reach the refinement phase, their training is
  part of the search, `training_seconds` is 0, and `best_arch_performance` is the validation AUC of the selected
  model in its last round of the search.
- `model_selection_end2end` is a demonstration on a small sample: it scores and trains the models on the first
  3,200 rows of `frappe_train`, and `best_arch_performance` is the AUC of the selected model on the first 3,200
  rows of `frappe_valid`.
- The log is written to `/home/postgres/pgdata/trails_log_folder/`, one file per database session. The lines
  marked `[trails]` are the steps, as in the picture above; between them the log has the training of each model,
  batch by batch.
- `config/trails.ini` holds the parameters of the system, for every dataset: the device, the folders for data
  and logs, the settings of the two phases, and where the database and the two services are. What the system
  knows about a dataset (search space, sizes of the model inputs) is in the table `DATASETS` of
  `model_selection/src/config.py`; `uci_diabetes` and `criteo` are the other two.
- The procedure is defined in `pg_extension/procedures.sql`, with four more: the same selection for a workload
  of given N and K, both of them with the refinement phase on a GPU through the two services, and the selection
  step by step. The functions of the extension that they call are in `pg_extension/src/lib.rs`; each of them
  calls the Python function of the same name in `model_selection/pg_interface.py`.

### In PostgreSQL, with the refinement phase in a service

The filtering phase runs inside the database, and the refinement phase is done by the refinement service, which
can run on another machine, next to a GPU. It gets the rows from the cache service, which reads the tables.

```bash
# in the container: start the two services; they keep running, and their output goes to /project/work
cd /project/work
nohup python /project/Trails/cache_service/cache_service.py > cache_service.log 2>&1 &                 # port 8093
nohup python /project/Trails/model_selection/refinement_service.py > refinement_service.log 2>&1 &    # port 8095; --device cuda:0 trains on a GPU
```

```sql
-- Score N = 100 models in the database and let the service select one of the best K = 2 by training them.
CALL model_selection_workloads_gpu('frappe', ARRAY['col1', 'col2', 'col3', 'col4','col5','col6','col7','col8','col9','col10', 'label'], 100, 2, '/project/Trails/model_selection/config/trails.ini');
--  NOTICE:  model_selection result: {"best_arch":"240-384-512-384","best_arch_performance":0.8422,"profiling_seconds":0.0,"search_seconds":63.29,"training_seconds":0.0}
```

- `model_selection_end2end_gpu` takes a time budget instead of N and K, like `model_selection_end2end`.
- Both read the whole training table. The PyTorch of the image is the CPU build, so in the image the service
  trains on the CPU; the call above takes about a minute.
- The service writes its log to `/project/work/log_refinement_service/`. The addresses of the two services are in
  `[services]` of `trails.ini`.

### From Python, without the database

```bash
# once per dataset: turn the dataset files into tensors, stored next to them
python model_selection/src/data/libsvm_to_tensors.py --dataset frappe
# select a model for Frappe with a time budget of 60 seconds
python model_selection/main.py --budget=60 --dataset=frappe
```

This scores models on the Frappe training file and trains the best of them: with 60 seconds, 400 models are
scored and 4 are trained for one epoch each. The log is written to `logs_default/`; its last line gives the
selected model and the same three times as above. `python model_selection/main.py --help` lists the options; they are defined in
`model_selection/src/config.py`.

## 3. The repository

| Folder | Content |
|---|---|
| `model_selection/` | the model selection engine in Python: `src/` (search spaces, filtering phase, refinement phase, coordinator), `pg_interface.py` (the functions the extension calls), `main.py` (the command line), `refinement_service.py` (the refinement service), `config/` (the parameters of the system in the database, the weights of JacFlow) |
| `pg_extension/` | the PostgreSQL extension in Rust: database functions that call the engine; `procedures.sql`, the SQL procedures built on them |
| `cache_service/` | the data cache service that feeds training from the database |
| `experiments/` | the experiments of the paper: `reproduce.py` runs them, one file per table and figure (`table2.py`, `fig7.py` ... `fig14.py`); the measured times they read (`measured/`); the scripts that built the benchmark data (`benchmark/`); what they write goes to `out/` |
| `docker/` | the `Dockerfile` of the image, and `db.sh`, which starts the database and loads the datasets |
| `docs/` | the paper of this version (`paper_reproduced.pdf`), the description of the benchmark data (`benchmark_data.md`), the figure above and the script that draws it (`architecture.png`, `architecture.py`) |

## 4. Reproduce the experiments of the paper

To reproduce all experiments of the paper, see [`reproduce.md`](reproduce.md).

## Citation

```
Naili Xing, Shaofeng Cai, Gang Chen, Zhaojing Luo, Beng Chin Ooi, Jian Pei.
Database Native Model Selection: Harnessing Deep Neural Networks in Database Systems.
PVLDB, 17(5): 1020 - 1033, 2024. doi:10.14778/3641204.3641212
```

[release]: https://github.com/nusdbsystem/Trails/releases/tag/v1.0
