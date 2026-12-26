"""What the files of the experiments share: the two folders and three small helpers."""
import contextlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# Measured times, kept in the repository: the commands read them and cannot make them.
#   fig10b_data_waiting_time.json       Fig. 10b                  python experiments/fig10.py
#   fig11_filtering_latency.json        Fig. 11, and Fig. 10a     experiments/fig11.sh, then fig11.py collect
#   fig12a_criteo_scoring_seconds.json  Fig. 12a: the seconds of scoring each Criteo model once, logged at the
#                                       time of the paper
MEASURED = os.path.join(HERE, "measured")
# Everything the commands write: result files, panels, logs. Not kept in the repository.
OUT = os.path.join(HERE, "out")


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def write_json(path: str, data, indent: int = None) -> str:
    with open(path, "w") as f:
        json.dump(data, f, indent=indent)
    return path


def quiet(fn, *args, **kwargs):
    """Calls fn and drops what it prints: the engine reports every step of every selection."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)
