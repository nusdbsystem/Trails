# Reproducing the experiments of the paper

We release a new Docker image of TRAILS, in which the random seeds are unified and the versions are fixed:
PostgreSQL 14.9, pgrx 0.9.7 and Python 3.8. Under the new Docker environment, some results are slightly different
from those in the original paper, but the main conclusions are exactly the same.

- [`docs/paper_reproduced.pdf`](docs/paper_reproduced.pdf) is the paper with the numbers and figures of
  this version. Text that differs from the original paper is blue. Table 2 and Figures 7 to 14 were made again.
- Every number that changed is listed below, figure by figure, next to the one of the original paper.

Contents: [1. Setup](#1-setup) · [2. Commands](#2-commands) · [3. Where the numbers come from](#3-where-the-numbers-come-from) ·
[4. Notes for each table and figure](#4-notes-for-each-table-and-figure) ·
[5. Measuring Fig. 10b and Fig. 11 again](#5-measuring-fig-10b-and-fig-11-again) ·
[6. Building the benchmark data from scratch](#6-building-the-benchmark-data-from-scratch) ·
[7. Notes on the code](#7-notes-on-the-code)

## 1. Setup

There are three ways. With the first, nothing has to be built.

### 1.1 The ready-made Docker image

Download `trails_docker.tar.gz` (1.1 GB) from the [release page][release] to any folder. Then:

```bash
wget https://github.com/nusdbsystem/Trails/releases/download/v1.0/trails_docker.tar.gz   # or with a browser
docker load < trails_docker.tar.gz                          # gives the image trails:release
docker run -d --name trails --shm-size=8g trails:release
docker exec trails git clone https://github.com/nusdbsystem/Trails.git .    # the code, into /project/Trails
docker exec trails bash docker/db.sh start                        # starts PostgreSQL
docker exec -it trails bash                                 # a shell in /project/Trails, the repository
```

The image holds PostgreSQL 14.9 with the TRAILS extension, Python 3.8 with the packages, the benchmark data, and
Frappe and Diabetes as files and as tables; the list is in the [README](README.md). The code is not in it: the
`git clone` line puts the current version of this repository into the container. Criteo is not in it either (15 GB). Only measuring Fig. 10b and Fig. 11 again on Criteo needs it; [Section 5](#5-measuring-fig-10b-and-fig-11-again)
says how to add it.

### 1.2 Building the image yourself

Two archives go into the folder that holds this repository: `trails_exp_data.tar.gz` (0.2 GB) from the
[release page][release], and `nas_bench_tabular.tar.gz` (0.3 GB) from
[NAS-Bench-Tabular](https://github.com/NLGithubWP/NAS-Bench-Tabular). Download and unpack them there:

```bash
wget https://github.com/nusdbsystem/Trails/releases/download/v1.0/trails_exp_data.tar.gz
wget https://github.com/NLGithubWP/NAS-Bench-Tabular/releases/download/v1.0/nas_bench_tabular.tar.gz
tar -xzf trails_exp_data.tar.gz
tar -xzf nas_bench_tabular.tar.gz -C exp_data/benchmark --strip-components=1
```

This gives:

```
<folder>/
    Trails/                              this repository
    trails_exp_data.tar.gz
    nas_bench_tabular.tar.gz
    exp_data/                            unpacked from the two archives
        benchmark/                       scores and training results of every model (0.5 GB); docs/benchmark_data.md describes the files
            scores/                      training-free scores of each model
            trained/                     accuracy or AUC and time of each model after each epoch
            architectures/               the architecture of each NAS-Bench-201 model
                                         (the files mlp_sp_* of scores/ and trained/ are NAS-Bench-Tabular)
        data/
            frappe/{train,valid,test}.libsvm
            uci_diabetes/{train,valid,test}.libsvm
            criteo/{train,valid,test}.libsvm       not in the archive; see below
```

Criteo is needed only to measure Fig. 10b and Fig. 11 again. Get `criteo.zip` (15 GB unpacked) from the data links
in the README of https://github.com/WeiyuCheng/AFN-AAAI-20 and put its three files into
`exp_data/data/criteo/`.

Then build the image ([`docker/README.md`](docker/README.md) says what each step installs) and go on with the
`docker run` line of 1.1:

```bash
cd Trails
docker build -t trails:release -f docker/Dockerfile --build-context exp_data=../exp_data .
```

This is the image of 1.1: the data is at `/project/exp_data` and the repository goes to `/project/Trails`.

### 1.3 Without Docker

Everything except Fig. 10b and Fig. 11 is computed from the benchmark data and needs no database. Unpack
the two archives as in 1.2, then:

```bash
cd Trails
python3 -m venv venv && . venv/bin/activate
pip install -r experiments/requirements.txt                  # the versions we used with Python 3.10
```

We ran every command both ways, with these packages and with the Python 3.8 of the container: all result files
agree, up to the last digit of a floating-point number.

## 2. Commands

Run them in the repository folder (in the container: `/project/Trails`).

```bash
python experiments/reproduce.py all --jobs 16                # every table and figure: 12 minutes on 16 cores the first time
python experiments/reproduce.py fig8 speedup --jobs 16       # or some of them
python experiments/reproduce.py fig13 --dataset cifar10      # or one panel
```

- Each command prints its numbers and writes everything to `experiments/out/`, named after the figure: the
  result files (`fig8_criteo.json`, `fig9.json`, ...) and the panels (`fig8_criteo.pdf`, `fig9a.pdf`, ...).
- `experiments/reference_output/` holds the files that these commands wrote when the reproduced paper was made:
  every panel and every result file, except the six per-run files `fig8_<dataset>_training_based.json` (77 MB,
  made again by `fig8`). Compare your `experiments/out/` with it.
- A command is a table or a figure, and the file of the same name in `experiments/` holds its experiment and its
  drawing (`fig8` → `fig8.py`).
- The commands can be given in any order. A command that needs the results of another one makes them first:
  `speedup` and `fig9` need the result files of `fig8`.
- The data folder is taken as `../exp_data`; `--data <folder>` names another one.
- Three files hold measured times, which `reproduce.py` cannot make. They are in the repository, in
  `experiments/measured/`: `fig10b_data_waiting_time.json` and `fig11_filtering_latency.json` (also used by
  Fig. 10a), both measured in PostgreSQL for this version
  ([Section 5](#5-measuring-fig-10b-and-fig-11-again) measures them again), and
  `fig12a_criteo_scoring_seconds.json`, the seconds to score each Criteo model, logged at the time of the paper.
- The numbers of the original paper are quoted in [Section 4](#4-notes-for-each-table-and-figure) next to the new
  ones; the commands do not print them.

| Paper | Command | Time | Source | File (`experiments/`) |
|---|---|---|---|---|
| Table 2 (Section 3.2) | `table2`, then `table2_rank` for the last column | 20 s | benchmark lookup | `table2.py` |
| Weights of JacFlow, Eq. 3 (Section 3.3) | `weights`; `weights --save` writes them to `model_selection/config/jacflow_weights.ini` | 5 s | linear regression on the benchmark | `table2.py` |
| Fig. 7 (Section 6.3.1) | `fig7` | 30 s | benchmark lookup | `fig7.py` |
| Fig. 8: 2Phase-MS, Training-Free MS, Training-Based MS (Section 6.3.2) | `fig8` | 8 min on 16 cores the first time, 2 min afterwards | benchmark lookup | `fig8.py`, `fig8_check.py`, `benchmark/filter_runs.py` |
| Fig. 8 d–f: ENAS, DARTS, KNAS, TE-NAS points | – | – | values quoted from the literature | `fig8.py` (`OTHER_PAPERS`) |
| Fig. 8 a–c: KNAS points | – | – | results of `benchmark/knas.py` at the time of the paper, not run again | `fig8.py` (`TABULAR_PANELS`) |
| Speed-ups (Section 6.3.2) | `speedup` | seconds | benchmark lookup: the result files of Fig. 8 | `fig8.py` |
| Fig. 9a (Section 6.4.1) | `fig9` | seconds | calculated | `fig9.py` |
| Fig. 9b (Section 6.4.1) | `fig9` | seconds | benchmark lookup: the result files of Fig. 8 | `fig9.py` |
| Fig. 10a (Section 6.4.2) | `fig10` | seconds | calculated from measured times | `fig10.py` |
| Fig. 10b (Section 6.4.2) | `fig10` | seconds | measured in PostgreSQL | `fig10.py` |
| Fig. 11 (Section 6.4.2) | `fig11` | seconds | measured in PostgreSQL | `fig11.py`, `fig11.sh`, the database function `benchmark_filtering_latency_in_db` |
| Fig. 12 (Section 6.5.1) | `fig12` | 1 min | simulated on stored times | `fig12.py` |
| Fig. 13 (Section 6.6) | `fig13` | 40 s | benchmark lookup | `fig13.py` |
| Fig. 14 (Section 6.6) | `fig14` | 2 min | benchmark lookup | `fig14.py` |

Not covered: the ImageNet numbers of Section 6.5.2. They were not run again.

## 3. Where the numbers come from

- **Benchmark lookup.** As usual with NAS benchmarks, every model was trained once and its accuracy and time
  were stored for each epoch; it was also scored once with each training-free metric. The search algorithms
  then run on these records. NAS-Bench-101 and NAS-Bench-201 are public. The table of DNNs for tabular data is
  ours: 160,000 models on Frappe and on Diabetes, 10,000 on Criteo.
- **Calculated.** A formula over measured times per model and per epoch.
- **Simulated.** Measured times of single models are distributed over several virtual workers.
- **Measured.** Wall-clock times of the system running in PostgreSQL.

Epochs a model is trained for: 14 on Frappe, 1 on Diabetes, 10 on Criteo, 200 on NAS-Bench-201, 108 on
NAS-Bench-101. Run r of an experiment starts from `random.seed(r)`, so a command gives the same numbers every
time.

## 4. Notes for each table and figure

Every table and figure is described in the same four parts, followed by one paragraph on the conclusion:

1. **Setting**: what the experiment does.
2. **How to reproduce**: the command.
3. **Result**: the numbers of this version.
4. **Compared with the original paper**: the numbers of the original paper next to the new ones.

### 4.1 Table 2 and the weights of JacFlow (Sections 3.2 and 3.3)

**Setting.** As described in the paper, Table 2 gives the Spearman rank correlation (SRCC) between the score of
each training-free metric and the actual performance of the models, for NAS-Bench-101, for NAS-Bench-201 on
three image datasets and for the DNN search space on three tabular datasets. It is computed from the stored
scores of all models of each search space, against the result after the epochs of
[Section 3](#3-where-the-numbers-come-from). JacFlow (Eq. 3) is `w1 * log(1 + SynFlow) + w2 * NASWOT`, computed
for each model on its own, with one learned pair of weights per search space.

The scores are computed with Xavier initialisation, an all-ones input of one row for SynFlow, and signed scores.
Live scoring in the filtering phase (`FilteringEvaluator._evaluate_online`) scores the same way: for each
architecture it builds two models, SynFlow on the one without batch normalisation with an all-ones input of one
row, NASWOT on the one with batch normalisation.

**How to reproduce.**

```bash
python experiments/reproduce.py table2 table2_rank weights      # 25 seconds
```

`table2` computes the table and `table2_rank` its last column, the average rank. `weights` learns the weights of
JacFlow again (linear regression on 1,000 randomly sampled models of each dataset, scaled to w1 + w2 = 1) and
compares them with `model_selection/config/jacflow_weights.ini`, the only place that holds them
(`src/filtering/jacflow.py` reads it).

**Result.**
- JacFlow row: 0.41, 0.83, 0.84, 0.81, 0.78, 0.70, 0.76.
- Average rank: JacFlow 1.14, SynFlow 2.29, NASWOT 2.71, NTKCond 3.86. JacFlow is first on six of the seven
  datasets; on Frappe SynFlow is ahead by 0.003 (0.782 against 0.779).
- Weights (w1, w2): (0.66, 0.34) for NAS-Bench-101, (0.22, 0.78) for NAS-Bench-201 and (0.98, 0.02) for the DNN
  space.
- Scoring again: 3,000 newly scored models per tabular dataset give the same SRCC as the stored scores, within
  0.001 (`reproduce.py offline --scores <folder>`, after `benchmark/score_models.sh <dataset>`). On 200 Frappe
  models the live JacFlow scores differ from the stored ones by +0.03 on average (spread 0.20, scores between 8
  and 14; rank correlation 0.985).

**Compared with the original paper.**

| JacFlow | NB101 | C10 | C100 | IN16 | Frappe | Diabetes | Criteo | Average rank |
|---|---|---|---|---|---|---|---|---|
| Original paper | 0.42 | 0.83 | 0.83 | 0.81 | 0.77 | 0.69 | 0.75 | 1.00 |
| This version | 0.41 | 0.83 | 0.84 | 0.81 | 0.78 | 0.70 | 0.76 | 1.14 |

- Other rows: of the 70 cells of the table, 48 are within 0.01 of the original paper and 10 differ by 0.02
  to 0.03. Six cells of the Frappe column differ by 0.04 to 0.08 and six of the NB101 column by 0.10 to 0.14. No
  sign changed.
- JacFlow is the weighted average of SynFlow and NASWOT that the original paper describes. This version states
  its exact implementation (Eq. 3): `w1 * log(1 + SynFlow) + w2 * NASWOT`, with the weights of each search space
  given in the paper.

**The new result has the same conclusion as the original paper. JacFlow has the best average rank among the
training-free metrics with consistent signs, so it is the metric of the filtering phase.**

### 4.2 Fig. 7 (Section 6.3.1)

**Setting.** As described in the paper, the figure compares nine combinations of three training-free metrics
(JacFlow, SynFlow, SNIP) with three training-based algorithms (SUCCREJCT, SUCCHALF, full training), on six
datasets. N = 10,000 models are explored and the K = 100 with the highest score are refined; the performance of
the selected model and the time used are reported, as the median of 100 runs. The time of a point is the scoring
of all 10,000 models plus the refinement.

**How to reproduce.**

```bash
python experiments/reproduce.py fig7                            # 30 seconds
```

A benchmark lookup; the six panels are `experiments/out/fig7_<dataset>.pdf`.

**Result.** On the image datasets "JacFlow + SUCCHALF" is the best of the SUCCHALF combinations or on par with
the best of them, and it takes far less time than the combinations with SUCCREJCT or full training.

**Compared with the original paper.**
- The points of all six panels are new; the panels were drawn again.
- Text, original paper: "JacFlow + SUCCHALF" consistently outperforms the other combinations. This version:
  it "performs best among the SUCCHALF combinations or on par with the best of them" on the image datasets.

**The new result has the same conclusion as the original paper. JacFlow in the filtering phase and SUCCHALF in the
refinement phase make up 2Phase-MS. The statement is narrower than in the original paper: on the image datasets
the combination is the best of the SUCCHALF combinations or on par with the best of them.**

### 4.3 Fig. 8 and the speed-ups (Section 6.3.2)

**Setting.** As described in the paper, the time budget goes from seconds to hours, and for each budget the
model selected by 2Phase-MS is compared with the baselines on six datasets; the median and the 25–75% band of
validation AUC (tabular datasets) or test accuracy (NAS-Bench-201) are reported. No model is built, scored or
trained: everything is looked up in the benchmark.
- **2Phase-MS.** For each time budget the coordinator plans N, K and U; the filtering phase gives the best K of
  the first N models; SUCCHALF selects one of them. Every budget is a separate selection from the start.
- **Training-Free MS** gives the whole budget to the filtering phase. **Training-Based MS** is regularized
  evolution in which every model is trained for the epochs of the paper.
- **Search of the filtering phase.** For every run it is made once and stored
  (`exp_data/benchmark/filter_traces/`, 247 MB, made by the scripts when missing). A search of N models is the
  first N steps of that run. When N reaches the whole tabular search space (at most 100,000 models) the system
  scores the models one by one in random order instead of searching, and the lookup does the same.
- **Runs.** 50 on the tabular datasets and 100 on the image datasets (Training-Based MS: 50 runs, 100 on Criteo).
- **Times used for planning.** Tabular: seconds per scored model on CPU and per training epoch on GPU as
  measured for the paper (`src/benchmark/tabular.py`), for 2Phase-MS and for Training-Based MS alike.
  NAS-Bench-201: the epoch time of the largest model of the search space, so that a plan fits the budget
  whichever models are refined; Training-Based MS uses the training time stored for each model.
- **Keep-best rule of the figure.** The points of 2Phase-MS and of Training-Free MS show, for each run, the best
  of the models selected with this budget and with the smaller budgets drawn in the panel (`best_so_far` in
  `fig8.py`). The x-axis is the budget of the selection made with it; it does not add the smaller budgets. The
  result files keep every selection as it is, and the speed-ups do not use this rule. The red line is the best
  model of the benchmark after the epochs of the paper.
- **Speed-up** = first time at which the median of Training-Based MS reaches the target / smallest time budget
  with which the median of 2Phase-MS reaches it. Medians over the runs, rounded to two decimals, from the result
  files as they are (`speedup` in `fig8.py`). There is one rule for all datasets and a stated target each; the
  tabular targets are those of Section 6.4, which Fig. 9b uses too.

**How to reproduce.**

```bash
python experiments/reproduce.py fig8 speedup --jobs 16          # 8 minutes on 16 cores the first time, 2 minutes afterwards
python experiments/reproduce.py speedup --scan                  # the speed-up at every level that 2Phase-MS reaches
python experiments/fig8_check.py --base_dir ../exp_data         # the check, 20 seconds
```

The first run also makes the stored searches of the filtering phase and the runs of Training-Based MS (about 6
of the 8 minutes); later runs use them. The check compares the code, the data and the result files with
`fig8_expected.json`, which holds the drawn points of the six panels, the speed-ups, and the selections of a
small experiment; `fig8` and `speedup` run it after a full run.

**Result.**

| Dataset | Target | 2Phase-MS | Training-Based MS | Speed-up |
|---|---|---|---|---|
| Frappe | 98.00% validation AUC | 3.50 min | 28.1 min | 8.03x |
| Diabetes | 67.10% validation AUC | 2.93 min | 43.4 min | 14.79x |
| Criteo | 80.30% validation AUC | 201 min | 541.7 min | 2.69x |
| CIFAR-10 | 94.10% test accuracy | 93 min | 6230.8 min | 67.00x |
| CIFAR-100 | 72.32% test accuracy | 73 min | 4896.6 min | 67.08x |
| ImageNet16-120 | 46.40% test accuracy | 217 min | 31794.1 min | 146.52x |

- Numbers quoted in the text: on Frappe 98.00% with a budget of 3.5 minutes (KNAS: 97.94% in 3.9 minutes). On
  ImageNet16-120 45.87% with 193 minutes (KNAS: 44.63% in 333 minutes), and 45.87% with 161 minutes against
  42.38% of TE-NAS in 167 minutes (+3.49). On CIFAR-10, TE-NAS (93.90% in 37 minutes) is above 2Phase-MS with the
  same budget (93.69%); 2Phase-MS passes it with 93 minutes (94.22%).
- On Criteo the speed-up depends strongly on the target. With a budget of 22 seconds the coordinator gives all
  the time to the filtering phase, which scores 32 models and already selects one of 80.29% (median); the next
  step up comes with a budget of 201 minutes (80.32%), and Training-Based MS needs 20.8 minutes for each model
  it trains. The speed-up at every level (`speedup --scan`):

  | Criteo target | 80.26% | 80.27% | 80.28% | 80.29% | 80.30% | 80.31% | 80.32% |
  |---|---|---|---|---|---|---|---|
  | 2Phase-MS (min) | 0.21 | 0.33 | 0.37 | 0.37 | 201 | 201 | 201 |
  | Training-Based MS (min) | 166.7 | 208.3 | 291.7 | 416.7 | 541.7 | 729.2 | 1145.8 |
  | Speed-up | 803.54x | 635.08x | 792.84x | 1132.62x | 2.69x | 3.63x | 5.70x |

**Compared with the original paper.**

| Speed-up | Frappe | Diabetes | Criteo | CIFAR-10 | CIFAR-100 | ImageNet16-120 |
|---|---|---|---|---|---|---|
| Original paper | 8.12x | 7.30x | 24.38x | 52.10x | 27.27x | 26.89x |
| This version | 8.03x | 14.79x | 2.69x | 67.00x | 67.08x | 146.52x |

- Largest speed-up, quoted in the abstract and the introduction: 24.38x in the original paper, 146.52x in this
  version.
- Frappe, quoted in the text: 97.96% in 3.6 minutes in the original paper, 98.00% in 3.5 minutes in this
  version.
- ImageNet16-120, quoted in the text: 46.22% in 193 minutes in the original paper, 45.87% in this version;
  over TE-NAS, +3.83 in the original paper, +3.49 in this version.
- The sentence on higher accuracy than TE-NAS under an equal budget names no dataset in the original paper; in
  this version it names CIFAR-100 and ImageNet16-120.
- Criteo curve of 2Phase-MS: in the original paper it rises to 80.32% from a budget of 80 minutes on; in this
  version it stays near 80.28% up to a budget of 200 minutes.
- Runs on the tabular datasets: 9 on Frappe, 50 on Diabetes and 15 on Criteo in the original paper; 50 on
  each in this version.

**The new result has the same conclusion as the original paper. 2Phase-MS reaches the target of every dataset
earlier than Training-Based MS. The largest speed-up is larger than in the original paper (146.52x against
24.38x); on Criteo it is smaller (2.69x against 24.38x).**

### 4.4 Fig. 9 (Section 6.4.1)

**Setting.** The setting is as described in the paper.
- **Fig. 9a** compares three placements on a fixed workload of N = 1,500 models scored and K = 15 models
  trained, on the three tabular datasets: CPU only, GPU only, and TRAILS (filtering phase on CPU, refinement
  phase on GPU). It is calculated from the times per model and per epoch. On Diabetes the refinement counts 15
  epochs, since a model is fully trained after 1 epoch.
- **Fig. 9b** compares the GPU time that TRAILS and Training-Based MS need to reach a target AUC: 98.00% on
  Frappe, 67.10% on Diabetes, 80.30% on Criteo. It is computed from the result files of Fig. 8: the GPU time of
  Training-Based MS is the first time its median reaches the target; the GPU time of TRAILS is the refinement
  part of the smallest budget with which the median of 2Phase-MS reaches it.

**How to reproduce.**

```bash
python experiments/reproduce.py fig9                            # seconds; makes the result files of Fig. 8 first when they are missing
```

**Result.**
- Fig. 9a, GPU time saved by the hybrid placement: 1.25x on Frappe, 1.59x on Diabetes, 1.24x on Criteo.
- Fig. 9b, GPU time reduced by 10.75x on Frappe, 30.97x on Diabetes and 3.21x on Criteo. On Criteo the budget
  that reaches 80.30% is 201 minutes, of which 169 are refinement, against 542 minutes of Training-Based MS.

**Compared with the original paper.**

| | Frappe | Diabetes | Criteo |
|---|---|---|---|
| Fig. 9a, original paper | 1.37x | 1.43x | 1.37x |
| Fig. 9a, this version | 1.25x | 1.59x | 1.24x |
| Fig. 9b, original paper | 9.85x | 15.25x | 29.32x |
| Fig. 9b, this version | 10.75x | 30.97x | 3.21x |

- Largest reduction of GPU time, quoted in the abstract and the introduction: 29.32x in the original paper,
  30.97x in this version.

**The new result has the same conclusion as the original paper. The hybrid CPU/GPU placement saves GPU time on
every dataset, and TRAILS reaches the target with less GPU time than Training-Based MS on every dataset.**

### 4.5 Fig. 10 (Section 6.4.2)

**Setting.** As described in the paper, TRAILS is compared with TRAILS (Decoupled), which runs outside the
database.
- **Fig. 10a**: latency on Criteo of four workloads, N = 500, 1,000, 2,000 and 4,000 models scored and the best
  K = N/100 trained. It adds up four times:

  | Part | In which bar | Where it comes from |
  |---|---|---|
  | Scoring: N × seconds per model (CPU) | both, the same | the time per model of Fig. 8 and Fig. 9a (`src/benchmark/tabular.py`) |
  | Training: epochs of SUCCHALF × seconds per epoch (GPU) | both, the same | the time per epoch of Fig. 9a; SUCCHALF runs 5, 19, 56 and 115 epochs for the four workloads |
  | Waiting for data before training starts | both, different | measured for Fig. 10b |
  | Reading the data for scoring from outside the database | TRAILS (Decoupled) only | measured for Fig. 11b on the same four workloads (`measured/fig11_filtering_latency.json`): 1.0 s, 1.8 s, 3.9 s and 8.2 s for 500, 1,000, 2,000 and 4,000 models |

  The first two parts are not measured again for this figure, because they do not depend on what the figure
  compares: a model is scored by the same code and trained on the same device whether the system is integrated
  with the database or not. The last two parts are where the two designs differ, so both are measured in
  PostgreSQL.
- **Fig. 10b**: the waiting time for data before training starts, on the three tabular datasets. TRAILS: seconds
  until the cache service has retrieved the first batch (32 rows) from PostgreSQL and preprocessed it; the tables
  have a primary key on `id`, and a batch is read through it. TRAILS (Decoupled): seconds to load the whole
  training file with the loader for data files; exporting the table to that file is not counted.

**How to reproduce.**

```bash
python experiments/reproduce.py fig10                           # seconds
```

The command draws the figure from the measured times in `experiments/measured/`.
[Section 5](#5-measuring-fig-10b-and-fig-11-again) measures them again in PostgreSQL.

**Result.**

| Fig. 10a, models | TRAILS | TRAILS (Decoupled) |
|---|---|---|
| 500 | 966 s | 2,360 s |
| 1,000 | 3,057 s | 4,452 s |
| 2,000 | 8,365 s | 9,762 s |
| 4,000 | 17,105 s | 18,506 s |

| Fig. 10b, dataset | TRAILS | TRAILS (Decoupled) |
|---|---|---|
| Frappe | 0.008 s | 4.5 s |
| Diabetes | 0.012 s | 4.1 s |
| Criteo | 0.011 s | 1,393 s |

The Criteo file is loaded in full: 33,003,326 rows in 1,393 s.

TRAILS reads a batch through the primary-key index on `id` and does not scan the table. This makes reading the
first batch fast whatever the size of the table: about 10 ms on all three datasets, and 0.011 s on Criteo, whose
training table has 33 million rows.

**In Fig. 10a the two systems differ by almost, but not exactly, the same time at every workload: 1,394 s,
1,395 s, 1,397 s and 1,401 s for 500, 1,000, 2,000 and 4,000 models. This is how the figure is built, not a
mistake.** The difference has two parts:
- Refinement phase: the same 1,393 s at every workload. Training is the same calculation for both systems.
  What differs is the time waited for data before training starts, and that depends on the dataset, not on
  the number of models: TRAILS waits for the first batch, TRAILS (Decoupled) loads the whole training file
  once, however many models are explored.
- Filtering phase: 1.0 s, 1.8 s, 3.9 s and 8.2 s, so it grows with the number of models. Scoring is the same
  calculation for both systems. What differs is reading the data: TRAILS (Decoupled) scores outside the
  database, which takes about 2 ms longer per model (measured for Fig. 11b).

**Compared with the original paper.**

| Fig. 10a, models | Original paper: TRAILS, TRAILS (Decoupled) | This version: TRAILS, TRAILS (Decoupled) |
|---|---|---|
| 500 | 978 s, 2,781 s | 966 s, 2,360 s |
| 1,000 | 3,195 s, 4,997 s | 3,057 s, 4,452 s |
| 2,000 | 6,377 s, 8,179 s | 8,365 s, 9,762 s |
| 4,000 | 17,742 s, 19,544 s | 17,105 s, 18,506 s |

| Fig. 10b, dataset | Original paper: TRAILS, TRAILS (Decoupled) | This version: TRAILS, TRAILS (Decoupled) |
|---|---|---|
| Frappe | 0.078 s, 5.96 s | 0.008 s, 4.5 s |
| Diabetes | 0.116 s, 4.20 s | 0.012 s, 4.1 s |
| Criteo | 12.26 s, 1,814.5 s | 0.011 s, 1,393 s |

- The original paper gives the ratio of the two times of Fig. 10b (76x, 36x and 148x); this version gives the
  two times of each dataset.

**The new result has the same conclusion as the original paper. TRAILS is faster than TRAILS (Decoupled) at every
workload, and with the cache service the wait for data before training falls from seconds or minutes to about 10
ms.**

### 4.6 Fig. 11 (Section 6.4.2)

**Setting.** As described in the paper, the filtering phase executed inside PostgreSQL, through UDFs, is
compared with the same phase executed outside, reading the rows through psycopg2. 5,000 models are scored on
each of the three tabular datasets (Fig. 11a), and 500 to 4,000 models on Criteo (Fig. 11b).
- A batch has 64 rows, as at the time of the paper. Each side draws its own random architectures.
- Both sides score with the live JacFlow path, which follows offline scoring (two models per architecture, see
  4.1).
- Inside the database a model is scored with one call into Python, with its batch passed directly; the query is
  prepared once and the configuration file is read once per session (`pg_extension/src/bindings/ms.rs`,
  `model_selection/pg_interface.py`).
- Both sides run on the same four CPU cores, in turn, three times each; the figure shows the median.

**How to reproduce.**

```bash
python experiments/reproduce.py fig11                           # seconds
```

The command draws the figure from the measured times in `experiments/measured/`.
[Section 5](#5-measuring-fig-10b-and-fig-11-again) measures them again in PostgreSQL.

**Result.**

| Workload | Outside | Inside | Inside is faster by |
|---|---|---|---|
| Frappe, 5,000 models | 52.1 s | 50.0 s | 1.04x |
| Diabetes, 5,000 models | 70.0 s | 59.1 s | 1.18x |
| Criteo, 5,000 models | 61.6 s | 51.6 s | 1.19x |
| Criteo, 500 to 4,000 models | 6.2 s, 12.3 s, 24.5 s, 49.3 s | 5.2 s, 10.5 s, 20.6 s, 41.1 s | 1.17x to 1.20x |

- The gain comes from the data: retrieval and preprocessing take 5.6 / 14.6 / 13.7 s outside and 1.3 / 2.2 /
  2.2 s inside (4.4x to 6.5x). Computation is the same on both sides within 2%.
- Model initialization is 6% to 9% slower inside the database although the Python code is the same; on Frappe,
  with only 10 columns to read, this takes back part of the gain. The reason is the build of the Python
  interpreter: the extension runs the shared library `libpython3.8.so`, the version outside the database runs
  the `python3.8` executable. Run outside the database on the shared library, the same benchmark is 7.5% slower
  at initialization and 4% at computation (2,000 Frappe models, twice each). The figure keeps the stock
  `python3.8` for the version outside the database.

**Compared with the original paper.**

| Inside is faster by | Frappe, 5,000 models | Diabetes, 5,000 models | Criteo, 5,000 models | Criteo, 500 to 4,000 models |
|---|---|---|---|---|
| Original paper | 1.15x | 1.19x | 1.25x | 1.17x to 1.21x |
| This version | 1.04x | 1.18x | 1.19x | 1.17x to 1.20x |

**The new result has the same conclusion as the original paper. The filtering phase is faster inside the database
on every dataset and every workload, because the data is read inside it.**

### 4.7 Fig. 12 (Section 6.5.1)

**Setting.** As described in the paper, the figure shows how the two phases scale with more workers, on Criteo.
As at the time of the paper, it is a simulation on stored times.
- **Fig. 12a**: the time the filtering phase needs to reach the highest JacFlow score with 1, 2, 4 and 8 CPUs,
  median of 20 runs. The scores are the JacFlow scores of the benchmark, the ones behind Table 2 and Fig. 8. The
  seconds per model are the log of the time of the paper (`measured/fig12a_criteo_scoring_seconds.json`): each
  of the 10,000 models scored once on a CPU, 24 ms on average.
- **Fig. 12b**: the time the refinement phase needs to train 40 models with SUCCHALF on 1, 2, 4 and 8 GPUs.
- The simulation keeps a clock per worker and lets the worker that finishes first report next, so a run gives
  the same numbers every time.

**How to reproduce.**

```bash
python experiments/reproduce.py fig12                           # 1 minute
```

**Result.**
- Fig. 12a: 14.1 s, 6.6 s, 3.0 s and 1.6 s with 1, 2, 4 and 8 CPUs.
- Fig. 12b: 17,336 s, 9,414 s, 4,598 s and 3,242 s on 1, 2, 4 and 8 GPUs.

**Compared with the original paper.**

| | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Fig. 12a (CPUs), original paper | 106.7 s | 60.6 s | 28.0 s | 17.1 s |
| Fig. 12a (CPUs), this version | 14.1 s | 6.6 s | 3.0 s | 1.6 s |
| Fig. 12b (GPUs), original paper and this version | 17,336 s | 9,414 s | 4,598 s | 3,242 s |

- Axes of Fig. 12a: the time axis ends at 120 s and the y-axis shows the logarithm of the score in the original
  paper; in this version the time axis ends at 15 s and the y-axis shows the JacFlow score.

**The new result has the same conclusion as the original paper. Both phases scale with more resources: the time of
the filtering phase falls from 14.1 s to 1.6 s from 1 to 8 CPUs, and the time of the refinement phase from
17,336 s to 3,242 s from 1 to 8 GPUs.**

### 4.8 Fig. 13 (Section 6.6)

**Setting.** As described in the paper, for each time budget 400 randomly sampled models are given to each of
the three fixed-budget algorithms, UNIFORM, SUCCREJCT and SUCCHALF, which divides the time among them; 100 runs,
on four datasets.
- The budgets are the 12 of the original paper plus the 11 points halfway between them.
- Each epoch is charged with a fixed time: 2.8 s on Frappe (as in Fig. 9a) and, on NAS-Bench-201, the median
  first-epoch time of all models (19.4 s on CIFAR-10 and CIFAR-100, 55.9 s on ImageNet16-120). The 400 models of
  a run are drawn with a fixed seed.
- What each algorithm needs at least for 400 models: UNIFORM 400 epochs (one each), SUCCHALF 1,897 epochs (1,391
  on Frappe, where a model is trained for at most 14 epochs), SUCCREJCT 15,080 epochs (5,564 on Frappe). On
  CIFAR-10 these are 129, 614 and 4,879 minutes. With a smaller budget the algorithm cannot run, and its line
  starts where it can.

**How to reproduce.**

```bash
python experiments/reproduce.py fig13                           # 40 seconds
```

**Result.** Wherever SUCCHALF can run, it selects the best model of the three, on all four datasets, and it
reaches the best model with the smallest budget (CIFAR-10: 94.06% with 15,887 minutes; UNIFORM needs 28,185
minutes, SUCCREJCT does not reach it within 50,000). With budgets below its minimum, only UNIFORM gives a
result, a worse one. SUCCREJCT needs the largest budget.

**Compared with the original paper.**
- Where the line of SUCCHALF starts: in the original paper at budgets of less than a minute (for example
  93.75% on CIFAR-10 with 0.52 minutes); in this version at the smallest budget with which it can run, 614
  minutes on CIFAR-10.

**The new result has the same conclusion as the original paper. Wherever it can run, SUCCHALF selects the best
model of the three algorithms, and it reaches the best model with the smallest budget, so it is the budget
controller of the system.**

### 4.9 Fig. 14 (Section 6.6)

**Setting.** As described in the paper, the time budget is 4, 8, 16 or 32 minutes, and the ratio N/K of the
coordinator is set to 1, 2, 4, ... 1,024, on four datasets. For each budget and ratio the system makes one
selection, as for Fig. 8. 50 runs on Frappe and Criteo, 100 on CIFAR-10 and ImageNet16-120: the stored runs of
the filtering phase. All four panels are made in the same way.

**How to reproduce.**

```bash
python experiments/reproduce.py fig14                           # 2 minutes
```

The two image panels leave out the lowest points of the smallest ratios (down to 91.6% on CIFAR-10 and 36.8% on
ImageNet16-120), so that the other points can be told apart.

**Result.**
- With a small ratio the selected model is worse on every dataset: at N/K = 1 the K models that are trained are
  all the models that were scored. Compared with the best ratio of the same budget this costs up to 0.11 points
  on Frappe, 0.08 on Criteo, 2.0 on CIFAR-10 and 8.3 on ImageNet16-120.
- Of the 15 lines that are not flat, N/K = 64 has the best median in 9 and N/K = 128 in 7, more than any other
  ratio; with 64 or 128 every line is within 0.3 points of its best ratio, on the two tabular datasets within
  0.03.
- With N/K = 1,024 few models are left to train (8 to 62 on Frappe, 1 to 4 on the others), and the selected
  model is up to 0.15 points below the best ratio on Frappe, 0.2 on CIFAR-10 and 0.3 on ImageNet16-120.
- On Criteo the line for 4 minutes is flat: one epoch for each of two models takes 250 seconds, so the whole
  budget goes to the filtering phase whatever the ratio.

**Compared with the original paper.**
- Frappe and Criteo: the new lines follow those of the original paper. On Criteo with 8 minutes, 80.21 / 80.29 /
  80.27 at N/K = 1 / 64 / 256, in the original paper and in this version. The panels of the original paper go up
  to a ratio of 256, with 8 runs on Frappe and 105 on Criteo; this version goes up to 1,024, with 50 runs on
  each.
- CIFAR-10 and ImageNet16-120: the panels of the original paper fall for ratios above 300, by 0.4 to 1.3 points
  on CIFAR-10 and 1.2 to 3.5 on ImageNet16-120. In this version the selected model at N/K = 1,024 is at most 0.2 points
  below the best ratio on CIFAR-10 and 0.3 on ImageNet16-120.
- The y-axis of the tabular panels says "Test AUC" in the original paper and "AUC" in this version.

**The new result has the same conclusion as the original paper. A ratio N/K of about 100, the setting of the
system, finds high-performing models on all four datasets: with 64 or 128 every line is within 0.3 points of its
best ratio.**

## 5. Measuring Fig. 10b and Fig. 11 again

These two need PostgreSQL 14 with the extension and the datasets as tables, that is the container of
[Section 1.1](#11-the-ready-made-docker-image) or [1.2](#12-building-the-image-yourself).
[`docker/README.md`](docker/README.md) describes the tables, their index, and how the
extension is compiled.

**Criteo.** Its three files (15 GB) must be in the container at `/project/exp_data/data/criteo/`,
and its tables take another 17 GB.

```bash
# start the container with the folder of the three Criteo files mounted
docker run -d --name trails --shm-size=8g -v <folder with the Criteo files>:/project/exp_data/data/criteo:ro trails:release
docker exec trails git clone https://github.com/nusdbsystem/Trails.git .
docker exec trails bash docker/db.sh start
# load the tables (much longer than the seconds of Frappe and Diabetes)
docker exec trails bash docker/db.sh load criteo
```

Without Criteo, the commands below work for Frappe and Diabetes: leave `criteo` out.

```bash
# Fig. 11: the filtering phase outside and inside the database, in turn, three times each (about 35 minutes in all)
for job in "frappe 5000" "uci_diabetes 5000" "criteo 5000" "criteo 500" "criteo 1000" "criteo 2000" "criteo 4000"; do
  docker exec trails bash experiments/fig11.sh $job 3
done
docker exec trails python experiments/fig11.py collect /project/work/fig11   # writes measured/fig11_filtering_latency.json
docker exec trails python experiments/reproduce.py fig11

# Fig. 10b: waiting time for data (about 25 minutes and 16 GB of memory for the whole Criteo file;
#           --dataset frappe uci_diabetes takes seconds)
docker exec trails python experiments/fig10.py --data_dir /project/exp_data/data   # writes measured/fig10b_data_waiting_time.json
docker exec trails python experiments/reproduce.py fig10
```

- `fig11.sh` pins both versions to the same four idle cores and measures a repetition again when other jobs on
  the machine disturbed it. The seconds depend on the machine; what should come out again is how the two
  versions compare.
- After a change to the Rust code of the extension, build the image again; `docker/README.md` has the commands.

## 6. Building the benchmark data from scratch

The scripts that produced the benchmark data at the time of the paper are kept, and they write the files of
`exp_data/benchmark/` in their final format. They were not run again for this version, except the scoring of
3,000 models per tabular dataset (Section 4.1) and a check of the two scripts on Frappe: two models trained
again reach a validation AUC of 0.9672 and 0.9798 after 20 epochs (stored: 0.9687 and 0.9789), and 25 models
scored again are within 1% (NASWOT) and 12% (SynFlow) of their stored scores.

```bash
# DNNs on tabular data: train all models (GPU; many workers, each writes its own file), then join the workers' files
# (the shell first stores the dataset files as tensors, with model_selection/src/data/libsvm_to_tensors.py)
bash experiments/benchmark/train_models.sh frappe                          # and uci_diabetes, criteo
python experiments/benchmark/train_models.py --dataset frappe --merge

# score them with the training-free metrics; the result file is copied to exp_data/benchmark/scores/mlp_sp_<dataset>.npz
bash experiments/benchmark/score_models.sh frappe                          # and uci_diabetes, criteo

# NAS-Bench-101 and NAS-Bench-201: export the public benchmarks (needs `pip install nats_bench`), then score the models
python experiments/benchmark/export_nasbench101.py
python experiments/benchmark/export_nasbench201.py
bash experiments/benchmark/score_models.sh cifar10                         # and cifar100, ImageNet16-120

# the runs of the filtering phase that Fig. 8 and Fig. 14 read (made by these commands themselves when missing)
python experiments/benchmark/filter_runs.py --base_dir ../exp_data --workers 16
```

## 7. Notes on the code

- **Layout of the engine** (`model_selection/src/`). One folder per part of the system:

  | Path | Content |
  |---|---|
  | `model_selection.py` | the whole selection under a time budget, and each of its steps |
  | `coordinator.py` | splits the budget into N, K and U |
  | `filtering/` | the filtering phase: `runner.py` (its loop), `evaluator.py` (scores one model), `jacflow.py`, `metrics/` (one file per training-free metric, each naming its paper and reference implementation), `search/` (regularized evolution and the other search strategies) |
  | `refinement/` | the refinement phase: successive halving, successive rejects, uniform allocation, the trainer |
  | `search_space/` | the MLP space, NAS-Bench-101 and NAS-Bench-201 |
  | `benchmark/` | lookups in the benchmark data |
  | `data/` | data loaders |
  | `config.py`, `common/`, `utils/`, `logger/` | parameters, shared names, helpers |
  | `third_party/` | code of other projects, used unchanged |
- **Benchmark lookups** (`src/benchmark/`). A lookup takes the number of trained epochs (1 = after the first
  epoch) and never goes beyond the epochs of the paper. The benchmark is read from NumPy archives
  (`exp_data/benchmark/`); [`docs/benchmark_data.md`](docs/benchmark_data.md) describes the files.
- **Experiments** (`experiments/`). There is one file per table and figure, and the folder holds only what the
  tables and figures of the paper use. Every script takes the dataset as an argument. `benchmark/` holds the
  scripts of Section 6.
- **Parameters.** They are defined in one file, `model_selection/src/config.py`, in groups
  (`--filtering.tfmem`, `--loader.batch_size`, ...). What the system knows about a dataset is in its table
  `DATASETS`, so a command names the dataset only. The database functions take the dataset as their first
  argument and read one configuration file, `model_selection/config/trails.ini`.
- **Model selection in the database.** The two phases are `src/filtering/` and
  `src/refinement/`, the refinement service is `model_selection/refinement_service.py`, and the SQL
  procedures are in one file, `pg_extension/procedures.sql`. The models that `model_selection_end2end` and
  `model_selection_workloads` train are validated on rows of the table `<dataset>_valid`, and the performance
  returned for the selected model is its validation AUC in the last round of the refinement phase. The result
  reports three times apart: profiling, the search (the two phases, which the time budget limits), and the
  training of the selected model after the search, which the budget does not cover. This is the path that
  really trains; no experiment of the paper uses it.

[release]: https://github.com/nusdbsystem/Trails/releases/tag/v1.0
