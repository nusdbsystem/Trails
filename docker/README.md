# PostgreSQL with the TRAILS extension, in Docker

This folder holds two files: `Dockerfile`, which builds the image `trails:release`, and `db.sh`, which starts
PostgreSQL in a container and loads datasets. There are two ways to get the image, and both give the same one:

- load the ready-made image: a few commands, in the [README](../README.md) of the repository;
- build it from the `Dockerfile`, as described here.

## What is installed, and from where

The `Dockerfile` builds everything from public parts. The ready-made image was built from the same file.

| Part | Version | Comes from |
|---|---|---|
| Base image | Ubuntu 20.04 | the official `ubuntu:20.04` image on Docker Hub |
| PostgreSQL | 14.9 | source code, `https://ftp.postgresql.org/pub/source/v14.9/postgresql-14.9.tar.bz2`, compiled during the build |
| Rust | 1.74.0 | `rustup` (`https://sh.rustup.rs`); used during the build only, not in the image |
| `cargo-pgrx` (builds PostgreSQL extensions written in Rust) | 0.9.7 | crates.io; used during the build only |
| Python | 3.8, the one of Ubuntu 20.04 | – |
| PyTorch | 1.8.1, CPU build | `https://download.pytorch.org/whl/torch_stable.html` |
| Other Python packages | as in `model_selection/requirements.txt` | PyPI |
| The extension `pg_extension` | 0.1.0 | `pg_extension/` of this repository, compiled during the build |
| The benchmark data, Frappe and Diabetes | – | `exp_data/`, unpacked from `trails_exp_data.tar.gz` and `nas_bench_tabular.tar.gz` |

The official `postgres` image is not used. The extension is compiled against the PostgreSQL it runs in and runs
Python 3.8 inside the server, so the container builds its own PostgreSQL on Ubuntu 20.04. This is the setup the
figures were measured with; no other one was tried.

## The datasets

The database is loaded from three files per dataset, `train.libsvm`, `valid.libsvm` and `test.libsvm`. Each line
is one row: the label, then one `feature id:value` pair per column.

| Dataset | Columns | Rows (train / valid / test) | Where to get the files |
|---|---|---|---|
| Frappe | 10 | 202,027 / 57,722 / 28,860 | `trails_exp_data.tar.gz` |
| Diabetes | 43 | 81,412 / 10,177 / 10,177 | `trails_exp_data.tar.gz`; from `data/uci_diabetes/` of https://github.com/nusdbsystem/ARM-Net |
| Criteo | 39 | 33,003,326 / 8,250,124 / 4,587,167 | `criteo.zip` (15 GB unpacked) from the data links in the README of https://github.com/WeiyuCheng/AFN-AAAI-20 |

`trails_exp_data.tar.gz` is on the release page that the [README](../README.md) links to, and
`nas_bench_tabular.tar.gz` on that of [NAS-Bench-Tabular](https://github.com/NLGithubWP/NAS-Bench-Tabular).
Unpacked next to the repository with the commands of the README, they give the folder `exp_data/`, which the
container expects there:

```
<folder>/
    Trails/                                   this repository
    exp_data/
        benchmark/                            the data behind the figures of the paper
        data/
            frappe/{train,valid,test}.libsvm
            uci_diabetes/{train,valid,test}.libsvm
            criteo/{train,valid,test}.libsvm      to be added by hand, if wanted
```

## Steps

Run them in the repository folder. Docker must be installed and usable without `sudo`.

```bash
# 1. Build the image: PostgreSQL, the Python packages, the extension, the data, and the database with Frappe
#    and Diabetes as tables
docker build -t trails:release -f docker/Dockerfile --build-context exp_data=../exp_data .

# 2. Start a container and put the code into it
docker run -d --name trails --shm-size=8g trails:release
docker exec trails git clone https://github.com/nusdbsystem/Trails.git .       # into /project/Trails

# 3. Start the server on port 28814, register the extension in the database `pg_extension`
#    (CREATE EXTENSION pg_extension) and create the procedures (pg_extension/procedures.sql)
docker exec trails bash docker/db.sh start

# 4. Check: score 500 Frappe models outside and inside the database (about 20 seconds)
docker exec trails bash experiments/fig11.sh frappe 500 1
```

Step 4 prints two lines, `out` and `in`, with the seconds of each. If both are there, the server, the extension,
the Python packages and the tables all work. (Its output folder, `/project/work/fig11/frappe_500`, is not used by
any figure.)

To work on your own copy of the code instead of a clone, mount it: add `-v "$PWD":/project/Trails` to
`docker run` and leave out the `git clone` line. A mounted folder is written by the user of the container, so
build the image with your own ids: add `--build-arg UID=$(id -u) --build-arg GID=$(id -g)` to `docker build`.

In the container, `python` is the Python 3.8 with the packages, and `psql` connects to the database of TRAILS:

```bash
docker exec -it trails psql
docker exec -it trails bash          # a shell in /project/Trails
```

How to call TRAILS from here is in the [README](../README.md); how to measure Fig. 10b and Fig. 11 is in
[`reproduce.md`](../reproduce.md), Section 5.

## The tables and the index

`db.sh load <dataset>` makes three tables per dataset, `<dataset>_train`, `<dataset>_valid` and `<dataset>_test`:

```sql
CREATE TABLE frappe_train (id SERIAL PRIMARY KEY, label INTEGER, col1 TEXT, col2 TEXT, ..., col10 TEXT);
\copy frappe_train(label, col1, ..., col10) FROM STDIN DELIMITER ' '
ANALYZE frappe_train;
```

- One `TEXT` column per column of the data file; a value is stored as it is in the file, for example `451:1`.
- `id` numbers the rows in the order of the file.
- The primary key on `id` is the only index. TRAILS reads a batch with `WHERE id > ... ORDER BY id LIMIT ...`,
  which uses this index. No other index has to be built.

| Table | Rows | Table size | Index size |
|---|---|---|---|
| `frappe_train` | 202,027 | 21 MB | 4 MB |
| `uci_diabetes_train` | 81,412 | 23 MB | 2 MB |
| `criteo_train` | 33,003,326 | 11 GB | 707 MB |
| `criteo_valid` | 8,250,124 | 2.9 GB | 177 MB |
| `criteo_test` | 4,587,167 | 1.6 GB | 98 MB |

Frappe and Diabetes are loaded when the image is built. Criteo is not in the image: start the container with the
folder of its three files mounted, then load it, which takes much longer than the seconds of the other two.

```bash
docker run -d --name trails --shm-size=8g -v <folder with the Criteo files>:/project/exp_data/data/criteo:ro trails:release
docker exec trails bash docker/db.sh load criteo
```

With Criteo the whole database takes 17 GB, inside the container. To keep it in a folder of your machine
instead, also mount an empty folder at `/home/postgres/pgdata` (image built with your own ids, as above);
`db.sh start` then creates a new database there, and Frappe and Diabetes are loaded with `db.sh load` too.
To load only some of the files, for example the training file of Criteo:
`docker exec -e PARTS=train trails bash docker/db.sh load criteo`.

## The two files

| File | Where it runs | What it does |
|---|---|---|
| `Dockerfile` | `docker build`, on your machine | compiles PostgreSQL; installs Rust and `cargo-pgrx` and compiles the extension into that PostgreSQL; installs the Python packages; copies the benchmark data and the dataset files; creates the database and loads Frappe and Diabetes |
| `db.sh start` / `stop` | in the container | starts or stops the server; the first time it also creates the database, the extension and the procedures of `pg_extension/procedures.sql` |
| `db.sh load <dataset>` | in the container | the tables above |

The extension is compiled like this (the lines of the `Dockerfile`):

```bash
cargo pgrx init --pg14 /home/postgres/pg14.9/bin/pg_config          # once: tells pgrx which PostgreSQL to build for
cd pg_extension                                                     # Cargo.toml, Cargo.lock, src/, sql/
cargo pgrx install --release --pg-config /home/postgres/pg14.9/bin/pg_config
```

`pg_extension/Cargo.lock` fixes the versions of the Rust libraries to ones that compile with Rust 1.74.

**After a change to the code.** Python code needs nothing: the extension reads
`model_selection/pg_interface.py` from the repository when a database session first calls it, so a
new session uses the new code. After a change to the Rust code, build the image again with the command of
step 1, in your copy of the repository, and start a new container from it. Docker keeps the steps before the
extension (PostgreSQL, Rust, the Python packages, the data), so only the extension is compiled again and the two
datasets are loaded again.

**The archive of the release.** `docker save trails:release | gzip > trails_docker.tar.gz` writes the file that
the release page offers.

## Where things are

Everything is inside the image; a container needs nothing on your machine.

| In the container | What |
|---|---|
| `/project/Trails` | the code: cloned there, or your copy mounted there |
| `/project/exp_data` | the benchmark data (`benchmark/`) and the dataset files (`data/`) |
| `/home/postgres/pg14.9` | PostgreSQL with the extension |
| `/home/postgres/pgdata` | the database; the log of TRAILS is written to `trails_log_folder/` in it |
| `/home/postgres/venv` | Python 3.8 with the packages |
| `/home/postgres/pg.log` | the log of the server |
| `/project/work` | results of the measurements (`fig11/`) |

- Stop the server: `docker exec trails bash docker/db.sh stop`.
- After the machine or the container was restarted: `docker start trails`. The container starts the server by
  itself once the repository is in it.
- Remove the container: `docker rm -f trails`. What was changed in it is lost, except folders that were
  mounted.

## Without Docker

The `Dockerfile` and `db.sh` are short and can be followed by hand on a machine with Ubuntu 20.04 and Python 3.8.
Three things that are easy to miss:

- The server must be started with `PYTHONPATH` set to the Python packages and to
  `model_selection`, because the Python inside the server imports from there (`db.sh` sets it).
- `db.sh` starts the server from the repository folder.
- The functions of the extension take the dataset and the path of the configuration file
  (`model_selection/config/trails.ini`).
  It names the data folder (`base_dir = /project/exp_data/`) and the folders for logs and results; these must
  exist on the machine and be writable by the server. `fig11.sh` writes its own copy for each run.
