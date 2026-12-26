"""
Figure 10: TRAILS against TRAILS (Decoupled), the same system without the integration into the database.

    python experiments/reproduce.py fig10       draws both panels from the measured times
    python experiments/fig10.py                 measures the waiting times of (b) again; needs PostgreSQL

(b) Waiting time for data before the training of the refinement phase can start. MEASURED:
      TRAILS              The cache service is started for the training table, and training can begin as soon
                          as its first batch has been retrieved from PostgreSQL and preprocessed.
                          Measured: seconds from creating the service (CacheService) until its first batch is
                          there. Repeated --repeats times with a new service each; the median counts.
      TRAILS (Decoupled)  No cache service: all the training data is loaded and preprocessed before training
                          begins, with the loader of the system for data files (LibsvmDataset).
                          Measured: seconds of loading the whole train.libsvm (Criteo: 33 million rows, about
                          25 minutes and 16 GB of memory).
                          For a shorter run, --max_rows N stops the loader after N rows and scales the time to
                          the whole file by the number of rows (every row takes the same parsing; the pass that
                          counts the rows is timed in full). The result file says when a time is scaled.
    The measurement needs the three datasets as files (--data_dir, <dataset>/train.libsvm) and loaded into
    PostgreSQL (docker/db.sh load <dataset>), reachable the way cache_service/cache_service.py connects to it
    (USER, HOST, PORT, DB_NAME in that file). It writes experiments/measured/fig10b_data_waiting_time.json.

(a) Query latency on Criteo for workloads of N = 500 to 4000 explored models with K = N / 100. CALCULATED: the
    latency of a workload is the sum of parts measured separately:
      filtering phase     N * seconds per scored model (CPU)                   } the same for both systems,
      refinement phase    epochs of SUCCHALF for K models * seconds per epoch  } as in Figure 9(a)
      waiting for data    before training starts: with the cache service (TRAILS) or without it (Decoupled),
                          the Criteo times of (b)
      filtering outside   Decoupled only: the seconds the filtering phase takes longer outside the database
      the database        than inside, measured for Figure 11(b) on the same four workloads
                          (measured/fig11_filtering_latency.json)
    The two systems differ by the waiting time, which does not depend on the workload (1,393 s), plus the
    filtering outside the database, which grows with it but is small (1 to 8 s): the gap is almost the same at
    every workload.

Writes to experiments/out/: fig10a.pdf, fig10b.pdf and the numbers of both panels, fig10.json.
"""
import argparse
import os
import statistics
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import fig11, plot
from experiments.common import MEASURED, OUT, read_json, write_json
from experiments.fig9 import phase_seconds

WAITING_TIME_FILE = os.path.join(MEASURED, "fig10b_data_waiting_time.json")
DATASETS = ["criteo", "frappe", "uci_diabetes"]  # in the order of panel (b)
WORKLOADS = [500, 1000, 2000, 4000]  # N of panel (a), on Criteo; K = N / 100
BATCH_SIZE = 32  # the batch size of training (model_selection/config/trails.ini)


# ---------------------------------------------------------------- (b): measuring the waiting times
def columns_of(conn, table: str) -> list:
    """label, col1, col2, ...: every column but the id, in the order of the table."""
    cur = conn.cursor()
    cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s "
                "ORDER BY ordinal_position", (table,))
    return [row[0] for row in cur.fetchall() if row[0] != "id"]


def first_batch_seconds(cache_service, table: str, columns: list) -> float:
    """TRAILS: a new cache service for the table; seconds until its first batch is retrieved and preprocessed."""
    begin = time.time()
    service = cache_service.CacheService("train", cache_service.DB_NAME, table, columns, BATCH_SIZE)
    batch = service.get()
    seconds = time.time() - begin
    service.stop()  # so that it does not read ahead during the next measurement
    assert len(batch["y"]) == BATCH_SIZE
    return seconds


def whole_file_seconds(path: str, nfields: int, max_rows: int) -> tuple:
    """Decoupled: seconds to load the file with LibsvmDataset (scaled when it has more than max_rows rows),
    the rows of the file and the rows loaded."""
    import contextlib
    import io
    from src.data.tabular_loader import LibsvmDataset

    for _ in range(2):  # the loader counts the rows first; timed here with the file already read once
        begin = time.time()
        with open(path) as f:
            rows = sum(1 for _ in f)
        count_seconds = time.time() - begin
    begin = time.time()
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        dataset = LibsvmDataset(path, nfields, max_load=max_rows if 0 < max_rows < rows else -1)
    load_seconds = time.time() - begin
    parse_seconds = load_seconds - count_seconds
    return count_seconds + parse_seconds * rows / dataset.nsamples, rows, dataset.nsamples


def measure(datasets: list, data_dir: str, repeats: int, max_rows: int) -> None:
    import psycopg2
    from cache_service import cache_service  # cache_service/cache_service.py

    result = read_json(WAITING_TIME_FILE) if os.path.exists(WAITING_TIME_FILE) else {}
    for name in datasets:
        table = f"{name}_train"
        conn = psycopg2.connect(database=cache_service.DB_NAME, user=cache_service.USER,
                                host=cache_service.HOST, port=cache_service.PORT)
        columns = columns_of(conn, table)
        conn.close()

        first = [first_batch_seconds(cache_service, table, columns) for _ in range(repeats)]
        seconds, rows, rows_loaded = whole_file_seconds(os.path.join(data_dir, name, "train.libsvm"),
                                                        len(columns) - 1, max_rows)
        r = result[name] = {
            "rows": rows, "batch_size": BATCH_SIZE,
            "first_batch_seconds": first,
            "with_cache_service": statistics.median(first),
            "rows_loaded_without_cache": rows_loaded, "scaled": rows_loaded < rows,
            "without_cache_service": seconds,
        }
        print(f"\n{name}: {rows} rows; first batch of {BATCH_SIZE}: {', '.join(f'{s:.3f}' for s in first)} s "
              f"(median {r['with_cache_service']:.3f} s); whole file: {seconds:.1f} s"
              + (f" (scaled from {rows_loaded} rows)" if r["scaled"] else "")
              + f"; ratio {seconds / r['with_cache_service']:.0f}x", flush=True)
        write_json(WAITING_TIME_FILE, result, indent=1)
    print("written:", WAITING_TIME_FILE)


def draw_waiting_time(waiting: dict, out_dir: str) -> str:
    """waiting: {dataset: {"with_cache_service": seconds, "without_cache_service": seconds, ...}}"""
    fontsize, width = 24, 0.25
    index = np.arange(len(DATASETS))
    fig, ax = plot.plt.subplots(figsize=(6.4, 3.7))
    ax.grid()
    for i, (key, label) in enumerate((("with_cache_service", 'TRAILS'), ("without_cache_service", 'TRAILS (Decoupled)'))):
        ax.bar(index + (i - 1) * width, [waiting[dataset][key] for dataset in DATASETS], width, alpha=0.8,
               color=plot.BAR_COLORS[i], hatch=plot.BAR_HATCHES[i], edgecolor='black', label=label)
    ax.set_ylabel('Wating Time (s)', fontsize=fontsize)
    ax.set_xticks(index)
    ax.set_xticklabels(["Criteo", "Frappe", "Diabete"], fontsize=fontsize)
    ax.set_yscale('log')
    ax.set_ylim(ymin=1e-3, ymax=10 ** 6)
    ax.tick_params(axis='both', labelsize=fontsize)
    fig.tight_layout()
    ax.legend(fontsize=17, loc='upper right', ncol=1)
    return plot.save(fig, os.path.join(out_dir, "fig10b.pdf"))


# ---------------------------------------------------------------- (a)
def filtering_outside_database() -> dict:
    """{N: seconds the filtering phase takes longer outside the database than inside}, from Figure 11(b)"""
    times = fig11.read()
    return {n: fig11.total(times[f"criteo_{n}"]["outside"]) - fig11.total(times[f"criteo_{n}"]["inside"])
            for n in WORKLOADS}


def latencies(waiting: dict, filtering_outside: dict) -> dict:
    """{N: [TRAILS, TRAILS (Decoupled)] seconds}"""
    out = {}
    for n in WORKLOADS:
        both_phases = sum(phase_seconds("criteo", "cpu", "gpu", n, n // 100))
        out[n] = [both_phases + waiting["criteo"]["with_cache_service"],
                  both_phases + waiting["criteo"]["without_cache_service"] + filtering_outside[n]]
    return out


def draw_latency(seconds: dict, out_dir: str) -> str:
    """seconds: {N: [TRAILS, TRAILS (Decoupled)]}"""
    from matplotlib.ticker import FuncFormatter
    fontsize, width = 25, 0.25
    index = np.arange(len(WORKLOADS))
    fig, ax = plot.plt.subplots(figsize=(6.4, 3.7))
    for i, label in enumerate(['TRAILS', 'TRAILS (Decoupled)']):
        ax.bar(index + (i - 1) * width, [seconds[n][i] for n in WORKLOADS], width, alpha=0.8,
               color=plot.BAR_COLORS[i], hatch=plot.BAR_HATCHES[i], edgecolor='black', label=label)
    ax.set_ylabel('Query Latency (s)', fontsize=fontsize)
    ax.set_xticks(index)
    ax.set_xticklabels([r"500 $m$", r"1k $m$", r"2k $m$", r"4k $m$"], fontsize=fontsize)
    ax.set_yscale('linear')
    ax.set_ylim(ymax=19999)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x * 1e-3)}k" if x >= 1000 else str(int(x))))
    ax.tick_params(axis='both', labelsize=fontsize)
    fig.tight_layout()
    ax.grid()
    ax.legend(fontsize=17, loc='upper left', ncol=1)
    return plot.save(fig, os.path.join(out_dir, "fig10a.pdf"))


# ---------------------------------------------------------------- the command of reproduce.py
def main(_, opt) -> None:
    waiting = read_json(WAITING_TIME_FILE)
    print("\n## Fig 10b (measured): waiting time for data before training starts\n"
          f"{'':14s}{'TRAILS (s)':>12s}{'TRAILS (Decoupled) (s)':>25s}{'reduced by':>12s}")
    for dataset in DATASETS:
        w = waiting[dataset]
        print(f"{dataset:14s}{w['with_cache_service']:12.3f}{w['without_cache_service']:25.1f}"
              f"{w['without_cache_service'] / w['with_cache_service']:11.0f}x"
              + (f"  (Decoupled scaled from {w['rows_loaded_without_cache']} of {w['rows']} rows)" if w["scaled"] else ""))
    seconds = latencies(waiting, filtering_outside_database())
    print("\n## Fig 10a (calculated): the two phases as in Fig 9a plus the waiting time on Criteo "
          "(Decoupled: plus filtering outside the database)\n"
          f"{'':10s}{'TRAILS (s)':>12s}{'TRAILS (Decoupled) (s)':>25s}")
    for n in WORKLOADS:
        print(f"N = {n:<6d}{seconds[n][0]:12.2f}{seconds[n][1]:25.2f}")
    plot.draw(draw_waiting_time, waiting, OUT)
    plot.draw(draw_latency, seconds, OUT)
    write_json(os.path.join(OUT, "fig10.json"), {
        "10a": {str(n): {"trails": seconds[n][0], "trails_decoupled": seconds[n][1]} for n in WORKLOADS},
        "10b": waiting}, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="*", default=DATASETS, choices=DATASETS)
    parser.add_argument("--repeats", type=int, default=5, help="measurements of the first batch")
    parser.add_argument("--data_dir", default="../exp_data/data", help="folder with the dataset files")
    parser.add_argument("--max_rows", type=int, default=-1,
                        help="load at most this many rows of a file and scale the time; -1 (default) loads everything")
    cli = parser.parse_args()
    measure(cli.dataset, cli.data_dir, cli.repeats, cli.max_rows)
