"""JacFlow (Equation 3 of the paper): s = w1 * log(1 + SynFlow) + w2 * NASWOT.

A model is scored on its own: compute its SynFlow and its NASWOT score and add them with the two weights of
its search space. Nothing else is needed, in particular no scores of other models.

SynFlow spans dozens of orders of magnitude (up to 1e91 in NAS-Bench-101), so its logarithm is used.
NASWOT already is a logarithm, log|K_H|.

Where the weights come from
---------------------------
The weights are learned, not chosen by hand. For each search space, w1 and w2 are fitted by linear regression
of the accuracy of trained models on [log(1 + SynFlow), NASWOT]:

  * 1,000 random models of each benchmark dataset of the search space, with the accuracy stated in Section 6.1
    (test accuracy after 108 / 200 epochs on NAS-Bench-101 / 201; validation AUC after 14, 1 and 10 epochs on
    Frappe, Diabetes and Criteo);
  * scaled to w1 + w2 = 1 and averaged over 20 random samples.

    python experiments/reproduce.py weights

learns them again from the benchmark data (about 10 seconds), prints them next to the values in the configuration
file, reports `DIFFERENT` if the two do not agree to two decimals, and prints the SRCC they give over all models
(Table 2). With `--save` it writes the learned weights to the configuration file.

The weights are kept in one configuration file, config/jacflow_weights.ini, and every part of the
system takes them from this module. Result of the command:

    search space    learned w1, w2    jacflow_weights.ini
    nasbench101     0.659, 0.341      0.66, 0.34
    nasbench201     0.217, 0.783      0.22, 0.78
    mlp_sp          0.982, 0.018      0.98, 0.02

Weights fitted on two datasets of a search space give the same SRCC on the third one (within 0.004), so a new
dataset of a known search space needs no trained models. A new search space needs its own pair of weights.

The weights belong to the mini-batch size the benchmark scores were computed with (128 for NAS-Bench-101, 32 for
the other two search spaces), because NASWOT grows with the size of the mini-batch.
"""
import configparser
import math
import os

from src.common.constant import CommonVars

# the configuration file with the weights: model_selection/config/jacflow_weights.ini
WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config", "jacflow_weights.ini")

_FILE_HEADER = """# Weights of JacFlow (Equation 3 of the paper), one pair per search space:
#
#     score = w_synflow * log(1 + SynFlow) + w_naswot * NASWOT
#
# The weights are learned, not chosen by hand:
#     python experiments/reproduce.py weights          learns them from the benchmark and compares them with this file
#     python experiments/reproduce.py weights --save   learns them and writes this file
# How they are learned is described at the top of src/filtering/jacflow.py, which reads this file.
"""


def load_weights(path: str = WEIGHTS_FILE) -> dict:
    """{search space: (w1 of SynFlow, w2 of NASWOT)} from the configuration file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"The file with the weights of JacFlow is missing: {path}")
    parser = configparser.ConfigParser()
    parser.read(path)
    return {space: (parser.getfloat(space, "w_synflow"), parser.getfloat(space, "w_naswot"))
            for space in parser.sections()}


def save_weights(weights: dict, path: str = WEIGHTS_FILE) -> None:
    """Write {search space: (w1, w2)} to the configuration file."""
    with open(path, "w") as f:
        f.write(_FILE_HEADER)
        for space, (w1, w2) in weights.items():
            f.write(f"\n[{space}]\nw_synflow = {w1:.2f}\nw_naswot = {w2:.2f}\n")


# search space: (w1 of SynFlow, w2 of NASWOT)
JACFLOW_WEIGHTS = load_weights()

# what Metric.score_timed stores when a score cannot be computed, e.g. NASWOT of a singular kernel matrix
NOT_COMPUTABLE = -1e8


def jacflow_score(synflow: float, nas_wot: float, space_name: str) -> float:
    """
    :param synflow: SynFlow score of the model
    :param nas_wot: NASWOT score of the model
    :param space_name: Config.NB101, Config.NB201 or Config.MLPSP
    :return: JacFlow score of the model, the higher the better
    """
    if space_name not in JACFLOW_WEIGHTS:
        raise ValueError(f"JacFlow has no weights for the search space '{space_name}' in {WEIGHTS_FILE}. "
                         f"Learn them first, see the top of src/filtering/jacflow.py.")
    w1, w2 = JACFLOW_WEIGHTS[space_name]
    synflow, nas_wot = float(synflow), float(nas_wot)
    if not math.isfinite(nas_wot):
        nas_wot = NOT_COMPUTABLE
    return w1 * math.log1p(abs(synflow)) + w2 * nas_wot


def jacflow_scores(all_scores: dict, space_name: str) -> dict:
    """
    For the pre-computed scores of a benchmark.
    :param all_scores: {model_id: {"synflow": score, "nas_wot": score, ...}}
    :return: {model_id: JacFlow score} for every model that has both scores
    """
    return {str(model_id): jacflow_score(s[CommonVars.PRUNE_SYNFLOW], s[CommonVars.NAS_WOT], space_name)
            for model_id, s in all_scores.items()
            if CommonVars.PRUNE_SYNFLOW in s and CommonVars.NAS_WOT in s}
