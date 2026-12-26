"""Re-run the paper's experiments from the shared data.

    python experiments/reproduce.py all --jobs 16             # every table and figure
    python experiments/reproduce.py fig13 --dataset cifar10   # one panel
    python experiments/reproduce.py fig8 speedup --jobs 16

A command is a table or a figure of the paper; the file of the same name holds its experiment and its drawing
(fig8.py also has the speed-ups, table2.py the weights of JacFlow). The commands drive the repository's own
classes (coordinator, SUCCHALF, UNIFORM, SUCCREJCT, filtering phase).
Everything is written to experiments/out/: result files (JSON) and panels (PDF), named after the figure.
Three files in experiments/measured/ were measured in PostgreSQL and are read (see experiments/common.py).
reproduce.md in the repository folder says what each command does.
"""
import sqlite3  # must be loaded before torch in some conda environments
import argparse
import logging
import os
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS", "1")  # the work is split over processes (--jobs), not threads

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments import fig7, fig8, fig9, fig10, fig11, fig12, fig13, fig14, table2
from experiments.common import OUT

IMAGE = ["cifar10", "cifar100", "ImageNet16-120"]
TABULAR = ["frappe", "uci_diabetes", "criteo"]
# command: (what runs it, the datasets it is run for; None: it is not per dataset)
COMMANDS = {
    "table2": (table2.table2, table2.SETTINGS),
    "table2_rank": (table2.table2_rank, None),
    "weights": (table2.weights, None),
    "fig7": (fig7.main, IMAGE + TABULAR),
    "fig8": (fig8.main, IMAGE + TABULAR),
    "speedup": (fig8.speedup_main, TABULAR + IMAGE),
    "fig9": (fig9.main, None),
    "fig10": (fig10.main, None),
    "fig11": (fig11.main, None),
    "fig12": (fig12.main, None),
    "fig13": (fig13.main, fig13.DATASETS),
    "fig14": (fig14.main, fig14.DATASETS),
    "offline": (table2.offline, TABULAR),  # not part of "all": it needs a new run of the scoring script
}
ALL = [name for name in COMMANDS if name != "offline"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="+", choices=list(COMMANDS) + ["all"])
    parser.add_argument("--dataset", nargs="*", help="default: every dataset of the command")
    parser.add_argument("--data", default=os.path.join(REPO, "../exp_data"),
                        help="the data folder (default: exp_data next to the repository)")
    parser.add_argument("--runs", type=int, help="default: the runs of the paper (100; tabular panels of fig8 and fig14: 50)")
    parser.add_argument("--jobs", type=int, default=6, help="processes")
    parser.add_argument("--scores", help="offline only: result folder of a new run of the scoring script")
    parser.add_argument("--save", action="store_true", help="weights only: write the learned weights to jacflow_weights.ini")
    parser.add_argument("--scan", action="store_true", help="speedup only: also print the speed-up at other targets")
    opt = parser.parse_args()
    opt.data = os.path.abspath(opt.data)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    os.environ.update(base_dir=opt.data, log_logger_folder_name=os.path.join(OUT, "logs"), log_file_name="reproduce.log")
    os.chdir(REPO)
    logging.disable(logging.CRITICAL)
    for name in (ALL if "all" in opt.command else opt.command):
        run, datasets = COMMANDS[name]
        for dataset in ([None] if datasets is None else opt.dataset or datasets):
            if datasets is not None and dataset not in datasets:
                print(f"{name} has no panel for {dataset}, skipped")
                continue
            begin = time.time()
            run(dataset, opt)
            print(f"[{name}{' ' + dataset if dataset else ''}: {time.time() - begin:.0f} s]", flush=True)
