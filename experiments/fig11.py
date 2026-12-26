"""
Figure 11: time of the filtering phase outside and inside PostgreSQL, split into JacFlow computation, model
initialization, and data retrieval and preprocessing.
  (a) 5,000 models on three datasets
  (b) Criteo for 500 to 4,000 models
In both panels the left bar of a pair is the filtering phase outside the database, the right one inside.

    python experiments/reproduce.py fig11       draws both panels from the measured times

The times are MEASURED in the Docker container and kept in experiments/measured/fig11_filtering_latency.json.
To measure them again:

    bash experiments/fig11.sh <dataset> <models> <repetitions>     in the container; runs both versions in turn:
        outside   python experiments/fig11.py outside ...: Python reads each batch with a SQL query (psycopg2)
        inside    the UDF benchmark_filtering_latency_in_db: Rust reads each batch through SPI
      Both score the models with the same Python code and write time_score_<...>.json, the times of every model.
    python experiments/fig11.py collect <folder with the runs>     sums them up into the measured file

Writes to experiments/out/: fig11a.pdf, fig11b.pdf and the numbers of both panels, fig11.json.
"""
import glob
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import plot
from experiments.common import MEASURED, OUT, read_json, write_json

LATENCY_FILE = os.path.join(MEASURED, "fig11_filtering_latency.json")
PARTS = ["compute", "init", "data"]  # in the order they are stacked in the figure
PART_LABELS = {"compute": "JacFlow Computation", "init": "Model Initialization",
               "data": "Data Retrieval & Preprocessing"}
PART_COLORS = {"data": plot.BAR_COLORS[0], "init": plot.BAR_COLORS[1], "compute": plot.BAR_COLORS[2]}
PART_HATCHES = {"data": plot.BAR_HATCHES[0], "init": plot.BAR_HATCHES[1], "compute": plot.BAR_HATCHES[2]}
SYSTEMS = ["outside", "inside"]  # left bar, right bar
# label in the panel -> "<dataset>_<models>", the setting measured
DATASETS = {"Frappe": "frappe_5000", "Diabete": "uci_diabetes_5000", "Criteo": "criteo_5000"}  # (a)
WORKLOADS = {r"500 $m$": "criteo_500", r"1k $m$": "criteo_1000", r"2k $m$": "criteo_2000",
             r"4k $m$": "criteo_4000"}  # (b)


# ---------------------------------------------------------------- measuring: the filtering phase outside the database
def score_outside_database(argv: list) -> None:
    """Scores --filtering.models_explore models of --dataset with the evaluator of the system, which reads every
    batch from PostgreSQL with a SQL query. Takes the options of the system (src/config.py); fig11.sh starts it.
    Writes time_score_<...>.json, the times of every model, to the result folder of the configuration."""
    from src.config import parse_args
    cfg = parse_args(argv)
    os.environ.setdefault("log_logger_folder_name", cfg.log_folder)
    os.environ.setdefault("log_file_name", f"filtering_outside_{cfg.dataset}_{cfg.device}_{int(time.time())}.log")
    os.environ.setdefault("base_dir", cfg.base_dir)

    import torch
    from src.common.structure import ModelAcquireData
    from src.filtering.search.sequence import SequenceSampler
    from src.filtering.evaluator import FilteringEvaluator
    from src.logger import logger
    from src.search_space.init_search_space import init_search_space
    from src.utils.io_tools import read_json as read_json_or_empty, write_json as write_json_file
    from src.utils.resource_usage import print_cpu_gpu_usage

    name = f"{cfg.search_space}_{cfg.dataset}_batch_size_{cfg.loader.batch_size}_{cfg.device}_{cfg.filtering.tfmem}.json"
    output_file = f"{cfg.result_dir}/score_{name}"
    # the monitor of CPU and memory of the paper's measurement runs along
    stop_event, thread = print_cpu_gpu_usage(interval=0.5, output_file=f"{cfg.result_dir}/resource_score_{name}")

    begin = time.time()
    search_space = init_search_space(cfg)
    evaluator = FilteringEvaluator(device=cfg.device,
                                   num_label=cfg.data.num_labels,
                                   dataset_name=cfg.dataset,
                                   search_space_ins=search_space,
                                   train_loader=None,
                                   is_simulate=False,
                                   metrics=cfg.filtering.tfmem,
                                   enable_cache=cfg.filtering.embedding_cache,
                                   database=cfg.database,
                                   data_source="sql")
    sampler = SequenceSampler(search_space)
    explored = 0
    result = read_json_or_empty(output_file)
    print(f"begin to score all, currently we already explored {len(result.keys())}")
    logger.info(f"begin to score all, currently we already explored {len(result.keys())}")
    while True:
        arch_id, arch_micro = sampler.sample_next_arch()
        if arch_id is None:
            break
        if arch_id in result:
            continue
        if explored >= cfg.filtering.models_explore:
            break
        model = ModelAcquireData(model_id=arch_id,
                                 model_encoding=search_space.serialize_model_encoding(arch_micro),
                                 batch_size=cfg.loader.batch_size)
        result[arch_id] = evaluator.evaluate(model)
        explored += 1
        if explored % 50 == 0:
            logger.info(f"Evaluate {explored} models")
            print(f"Evaluate {explored} models")

    if evaluator.if_cuda_avaiable():
        torch.cuda.synchronize()
    evaluator.summarise_time_usage()
    write_json_file(output_file, result)
    write_json_file(f"{cfg.result_dir}/time_score_{name}", evaluator.time_usage)
    print(time.time() - begin)

    print("Done, time sleep for 10 seconds")  # for the monitor to write its file
    time.sleep(10)
    stop_event.set()
    thread.join()


# ---------------------------------------------------------------- the measured times
def seconds_of(time_file: str) -> dict:
    """Seconds of the three parts in one run. The first two models warm up and are left out, as in the paper."""
    t = read_json(time_file)
    total = lambda key: sum(t[key][2:])
    return {"compute": total("track_compute"),
            "init": total("track_io_model_init"),
            "data": total("track_io_data_retrievel") + total("track_io_data_preprocess")}


def collect(runs_dir: str) -> dict:
    """{"<dataset>_<models>": {"outside" / "inside": {part: [seconds of each repetition]}}} from the folders
    <runs_dir>/<dataset>_<models>/{out,in}_<repetition> that fig11.sh writes."""
    result = {}
    for setting in sorted(os.listdir(runs_dir)):
        for system, prefix in (("outside", "out"), ("inside", "in")):
            runs = sorted(glob.glob(os.path.join(runs_dir, setting, f"{prefix}_*", "time_score_*.json")))
            if runs:
                seconds = [seconds_of(run) for run in runs]
                result.setdefault(setting, {})[system] = {part: [s[part] for s in seconds] for part in PARTS}
    return result


def read() -> dict:
    """{setting: {system: {part: seconds, the median of the repetitions}}}
    The median, because other jobs on the machine now and then slow one repetition down."""
    runs = read_json(LATENCY_FILE)
    return {setting: {system: {part: statistics.median(runs[setting][system][part]) for part in PARTS}
                      for system in SYSTEMS}
            for setting in runs}


def total(seconds: dict) -> float:
    return sum(seconds[part] for part in PARTS)


def show(times: dict) -> None:
    print(f"{'':18s}{'outside':>9s}{'inside':>9s}{'total':>8s}{'data part only':>16s}")
    for setting, t in times.items():
        print(f"{setting:18s}{total(t['outside']):9.1f}{total(t['inside']):9.1f}"
              f"{total(t['outside']) / total(t['inside']):7.2f}x{t['outside']['data'] / t['inside']['data']:15.2f}x")


# ---------------------------------------------------------------- the figure
def stacked_bar(ax, x: float, width: float, seconds: dict, with_labels: bool, zorder: int) -> float:
    """One bar with the three parts on top of each other; returns its height."""
    bottom = 0
    for part in PARTS:
        ax.bar(x, seconds[part], width, bottom=bottom, zorder=zorder, alpha=0.8, color=PART_COLORS[part],
               hatch=PART_HATCHES[part], edgecolor='black', label=PART_LABELS[part] if with_labels else None)
        bottom += seconds[part]
    return bottom


def draw_datasets(times: dict, out_dir: str) -> str:
    """Panel (a)"""
    width = 0.25
    fig, ax = plot.plt.subplots(figsize=(6.4, 4))
    for i, setting in enumerate(DATASETS.values()):
        for system, x in zip(SYSTEMS, (i - width / 2, i + width / 2)):
            stacked_bar(ax, x, width, times[setting][system], with_labels=i == 0 and system == SYSTEMS[0], zorder=10)
    tallest = max(total(times[setting][system]) for setting in DATASETS.values() for system in SYSTEMS)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS.keys(), fontsize=30)
    ax.set_ylim(0, 1.33 * tallest)  # room for the legend, as in the published panel (180 for bars up to 135)
    ax.set_ylabel('Breakdown Total Time \n of Filtering Phase (s)', fontsize=20)
    ax.legend(fontsize=12, loc='upper left', ncol=1)
    ax.tick_params(axis='both', which='major', labelsize=24)
    ax.grid(zorder=0)
    fig.tight_layout()
    return plot.save(fig, os.path.join(out_dir, "fig11a.pdf"))


def draw_workloads(times: dict, out_dir: str) -> str:
    """Panel (b)"""
    from matplotlib.ticker import FuncFormatter
    width = 0.35
    fig, ax = plot.plt.subplots(figsize=(6.4, 4.1))
    tops = {system: [] for system in SYSTEMS}
    for i, setting in enumerate(WORKLOADS.values()):
        # the bars of the system inside the database are drawn first: the legend takes their order
        for system, x in ((SYSTEMS[1], i + width / 2), (SYSTEMS[0], i - width / 2)):
            top = stacked_bar(ax, x, width, times[setting][system], with_labels=i == 0 and system == SYSTEMS[1], zorder=2)
            tops[system].append((x, top))
    ax.plot(*zip(*sorted(tops["inside"])), color='red', marker='*', linewidth=2)
    ax.plot(*zip(*sorted(tops["outside"])), color='green', marker='o', linewidth=2)

    ax.set_ylabel(".", fontsize=25, color='white')  # keeps the room for the label, which is placed by hand
    fig.text(0.001, 0.5, 'Breakdown Total Time \n of Filtering Phase (s)', va='center', rotation='vertical',
             fontsize=18)
    ax.set_xticks(range(len(WORKLOADS)))
    ax.set_xticklabels(WORKLOADS.keys(), rotation=0, fontsize=24)
    ax.legend(fontsize=12, ncol=1, loc='upper left')
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: '{:.0f}k'.format(x * 1e-3) if x >= 1e3 else '{:.1f}'.format(x)))
    ax.tick_params(axis='y', which='major', labelsize=17)
    ax.grid(True, zorder=1)
    fig.tight_layout()
    return plot.save(fig, os.path.join(out_dir, "fig11b.pdf"))


# ---------------------------------------------------------------- the command of reproduce.py
def main(_, opt) -> None:
    times = read()
    print("\n## Fig 11 (measured): seconds outside / inside the database, and how much faster inside")
    show(times)
    plot.draw(draw_datasets, times, OUT)
    plot.draw(draw_workloads, times, OUT)
    write_json(os.path.join(OUT, "fig11.json"), {"measured": times}, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "outside":
        score_outside_database(sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "collect":
        write_json(LATENCY_FILE, collect(sys.argv[2]), indent=1)
        show(read())
        print("written:", LATENCY_FILE)
    else:
        sys.exit(__doc__)
