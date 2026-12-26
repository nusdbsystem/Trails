"""
Table 2 and the weights of JacFlow (Eq. 3).

    python experiments/reproduce.py table2 [--dataset frappe]    SRCC of each training-free metric
    python experiments/reproduce.py table2_rank                  the last column: the average rank
    python experiments/reproduce.py weights [--save]             the weights of JacFlow, learned again
    python experiments/reproduce.py offline --scores <folder>    a new run of the scoring script against the
                                                                 stored scores

Table 2: Spearman's rank correlation between the score of a metric and the performance of the model after
training, over all models of the benchmark that have both. Performance as stated in Section 6.1: test accuracy
after 108 epochs (NAS-Bench-101) and 200 epochs (NAS-Bench-201), validation AUC after 14 epochs (Frappe),
1 epoch (Diabetes) and 10 epochs (Criteo).

Writes to experiments/out/: table2_<dataset>.json, table2_rank.json, jacflow_weights.json, offline_<dataset>.json.
"""
import sqlite3  # must be loaded before torch in some conda environments
import multiprocessing
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "model_selection")]  # for experiments.* and for the engine (src.*)
from experiments.common import OUT, read_json, write_json
from src import config

IMAGE = ["cifar10", "cifar100", "ImageNet16-120"]
TABULAR = ["frappe", "uci_diabetes", "criteo"]
SETTINGS = ["nb101"] + IMAGE + TABULAR  # the columns of Table 2; nb101: NAS-Bench-101 with CIFAR-10
SPACE_OF = {"nb101": "nasbench101", **dict.fromkeys(IMAGE, "nasbench201"), **dict.fromkeys(TABULAR, "mlp_sp")}
# name in the score tables -> name in Table 2
METRICS = {"grad_norm": "GradNorm", "nas_wot": "NASWOT", "ntk_cond_num": "NTKCond", "ntk_trace": "NTKTrace",
           "ntk_trace_approx": "NTKTrAppx", "fisher": "Fisher", "grasp": "GraSP", "snip": "SNIP", "synflow": "SynFlow"}
# the weights of JacFlow are learned from N_FIT random models per dataset, N_REPEAT times
N_FIT, N_REPEAT = 1000, 20


def benchmark_of(setting: str):
    """ids, {id: scores}, performance of each id: the models that are trained and scored."""
    from src.benchmark.interface import SimulateTrain
    from src.benchmark.image import ImgScoreQueryApi
    from src.benchmark.tabular import GTMLP
    if setting == "nb101":
        from src.benchmark.image import Gt101
        score, truth = ImgScoreQueryApi("nasbench101", "cifar10").data, Gt101()
        trained = set(truth.get_all_trained_model_ids())
        ids = [i for i in score if i in trained]
        return ids, score, [truth.get_c10_test_info(i, "cifar10", None)[0] for i in ids]  # None: after 108 epochs
    truth = SimulateTrain(SPACE_OF[setting])
    score = ImgScoreQueryApi("nasbench201", setting).data if setting in IMAGE else GTMLP(setting).mlp_score
    ids = [i for i in truth.query_all_model_ids(setting)
           if i in score and "synflow" in score[i] and "nas_wot" in score[i]]
    epochs = None if setting in IMAGE else config.DATASETS[setting].epochs  # None: after 200 epochs
    return ids, score, [truth.get_ground_truth(i, setting, epochs)[0] for i in ids]


# ---------------------------------------------------------------- Table 2
def table2(setting: str, opt=None) -> dict:
    from scipy.stats import spearmanr
    from src.filtering.jacflow import jacflow_score
    ids, score, performance = benchmark_of(setting)
    srcc = {}
    for metric, name in METRICS.items():
        x = np.array([float(score[i].get(metric, "nan")) for i in ids])
        computed = np.isfinite(x)
        srcc[name] = float(spearmanr(x[computed], np.array(performance)[computed])[0])
    jacflow = [jacflow_score(score[i]["synflow"], score[i]["nas_wot"], SPACE_OF[setting]) for i in ids]
    srcc["JacFlow"] = float(spearmanr(jacflow, performance)[0])
    print(f"\n## Table 2 {setting} ({len(ids)} models): SRCC of each metric")
    print("   " + "  ".join(f"{name} {value:+.2f}" for name, value in srcc.items()))
    write_json(os.path.join(OUT, f"table2_{setting}.json"), srcc, indent=1)
    return srcc


def srcc_of(setting: str) -> dict:
    """The column of Table 2 for one setting; computed first if `table2` has not been run for it."""
    path = os.path.join(OUT, f"table2_{setting}.json")
    return read_json(path) if os.path.exists(path) else table2(setting)


def table2_rank(_, opt) -> None:
    """Last column of Table 2: average rank, over the seven settings, of the metrics whose sign is the same in
    all of them."""
    from scipy.stats import rankdata
    t = {setting: srcc_of(setting) for setting in SETTINGS}
    names = list(t[SETTINGS[0]])
    same = [n for n in names if len({t[setting][n] > 0 for setting in SETTINGS}) == 1]
    # equal values share the better rank
    rank = lambda v: np.array([rankdata(-v[:, j], method="min") for j in range(len(SETTINGS))]).T.mean(1)
    v = np.array([[abs(t[setting][n]) for setting in SETTINGS] for n in same])
    exact, shown = rank(v), rank(np.round(v, 2))
    print("\n## Table 2\n" + f"{'':10s}" + "".join(f"{setting[:8]:>9s}" for setting in SETTINGS)
          + "   same sign   average rank (by the two decimals shown)")
    for n in names:
        k = same.index(n) if n in same else None
        print(f"{n:10s}" + "".join(f"{t[setting][n]:9.2f}" for setting in SETTINGS)
              + (f"   yes         {exact[k]:.2f} ({shown[k]:.2f})" if n in same else "   no"))
    write_json(os.path.join(OUT, "table2_rank.json"),
               {"same_sign": same, "average_rank": dict(zip(same, exact.tolist())),
                "average_rank_two_decimals": dict(zip(same, shown.tolist()))}, indent=1)


# ---------------------------------------------------------------- Eq. 3: the weights of JacFlow
def weights_data(setting: str) -> dict:
    """Of every trained model: [log(1 + SynFlow), NASWOT], performance, and whether both scores could be computed."""
    ids, score, performance = benchmark_of(setting)
    syn, wot = (np.array([float(score[i][k]) for i in ids]) for k in ("synflow", "nas_wot"))
    return {"x": np.column_stack([np.log1p(np.abs(syn)), wot]), "y": np.array(performance, float),
            "ok": (syn > 0) & (wot > -1e7)}


def weights(_, opt) -> None:
    """Learn w1, w2 of JacFlow, s = w1 * log(1 + SynFlow) + w2 * NASWOT, for each search space.

    Linear regression on the performance of N_FIT random models of every dataset of the search space; the
    weights are scaled to w1 + w2 = 1 and averaged over N_REPEAT random samples. The values the system uses are
    in model_selection/config/jacflow_weights.ini; this command shows that they are the learned ones, and the
    SRCC they give over all models. With --save the learned weights, rounded to two decimals, are written to
    that file.
    """
    from scipy.stats import rankdata
    from src.filtering.jacflow import JACFLOW_WEIGHTS, WEIGHTS_FILE, save_weights
    spaces = {sp: [d for d in SETTINGS if SPACE_OF[d] == sp] for sp in JACFLOW_WEIGHTS}
    if opt.jobs > 1:  # forked workers share the lookup tables that are already in memory
        with multiprocessing.get_context("fork").Pool(opt.jobs) as pool:
            data = dict(zip(SETTINGS, pool.map(weights_data, SETTINGS, chunksize=1)))
    else:
        data = {d: weights_data(d) for d in SETTINGS}
    ry = {d: rankdata(data[d]["y"]) for d in SETTINGS}
    srcc = lambda d, w: float(np.corrcoef(rankdata(data[d]["x"] @ np.asarray(w)), ry[d])[0, 1])

    def fit(parts):
        x, y = (np.concatenate(v) for v in zip(*parts))
        w = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0][:2]
        return w / np.abs(w).sum()

    rng = np.random.default_rng(0)
    W = {sp: [] for sp in spaces}
    without = {d: [] for d in SETTINGS}
    for _ in range(N_REPEAT):
        s = {}
        for d in SETTINGS:
            a = rng.choice(np.flatnonzero(data[d]["ok"]), N_FIT, replace=False)
            x, y = data[d]["x"][a], data[d]["y"][a]
            s[d] = x - x.mean(0), (y - y.mean()) / y.std()  # every dataset has its own level and scale of performance
        for sp, ds in spaces.items():
            W[sp].append(fit([s[d] for d in ds]))
            for d in ds:
                if len(ds) > 1:  # weights for a dataset from the other datasets of its search space
                    without[d].append(fit([s[e] for e in ds if e != d]))

    out = {"n_fit": N_FIT, "repeats": N_REPEAT, "weights": {}, "srcc": {}}
    print(f"\n## JacFlow weights (w1 SynFlow, w2 NASWOT), learned from {N_FIT} models per dataset, {N_REPEAT} samples")
    for sp, ws in W.items():
        m, lo, hi, used = np.mean(ws, 0), np.min(ws, 0), np.max(ws, 0), JACFLOW_WEIGHTS[sp]
        out["weights"][sp] = {"learned": m.tolist(), "w1_min": float(lo[0]), "w1_max": float(hi[0]), "config": list(used)}
        print(f"   {sp:12s} learned {m[0]:.3f}, {m[1]:.3f} (w1 from {lo[0]:.3f} to {hi[0]:.3f})   "
              f"in the config file {used[0]:.2f}, {used[1]:.2f}   "
              + ("OK" if np.allclose(np.round(m, 2), used) else "DIFFERENT: run again with --save"))
    if opt.save:
        w1 = {sp: round(float(np.mean(ws, 0)[0]), 2) for sp, ws in W.items()}
        save_weights({sp: (w1[sp], round(1 - w1[sp], 2)) for sp in W})
        print(f"   written to {os.path.relpath(WEIGHTS_FILE, REPO)}; the SRCC below still uses the weights read at the start")
    print(f"\n## SRCC of JacFlow over all models\n{'':16s}{'models':>8s}{'config':>7s}  {'each sample':>13s}  "
          f"{'without this dataset':>21s}  {'SynFlow':>8s}{'NASWOT':>8s}{'raw sum':>8s}")
    for d in SETTINGS:
        x, sp = data[d]["x"], SPACE_OF[d]
        each = [srcc(d, w) for w in W[sp]]
        wo = [srcc(d, w) for w in without[d]]
        o = out["srcc"][d] = {
            "config": srcc(d, JACFLOW_WEIGHTS[sp]), "sample_min": min(each), "sample_max": max(each),
            "without_this_dataset": float(np.mean(wo)) if wo else None,
            "synflow": float(np.corrcoef(rankdata(x[:, 0]), ry[d])[0, 1]),
            "nas_wot": float(np.corrcoef(rankdata(x[:, 1]), ry[d])[0, 1]),
            "raw_sum": float(np.corrcoef(rankdata(np.expm1(x[:, 0]) + x[:, 1]), ry[d])[0, 1])}
        print(f"{d:16s}{len(x):8d}{o['config']:7.3f}  {o['sample_min']:.3f}-{o['sample_max']:.3f}  "
              + (f"{o['without_this_dataset']:21.3f}" if wo else f"{'-':>21s}")
              + f"  {o['synflow']:8.3f}{o['nas_wot']:8.3f}{o['raw_sum']:8.3f}")
    write_json(os.path.join(OUT, "jacflow_weights.json"), out, indent=1)


# ---------------------------------------------------------------- a new run of the scoring script
def offline(dataset: str, opt) -> None:
    """Do scores from a new run of the offline scoring script reproduce the stored benchmark scores?

    --scores is the result folder of experiments/benchmark/score_models.py --filtering.tfmem=synflow,nas_wot.
    The SRCC is computed on the models of the new run, with the new scores and with the stored ones.
    """
    from scipy.stats import spearmanr
    from src.filtering.jacflow import jacflow_score
    from src.benchmark.store import ScoreTable
    ids, score, performance = benchmark_of(dataset)
    performance_of = dict(zip(ids, performance))
    new = ScoreTable.load_file(os.path.join(opt.scores, f"score_mlp_sp_{dataset}_batch_size_32_cpu.npz")).to_dict()
    m = [i for i in new if i in performance_of]
    auc = [performance_of[i] for i in m]
    table = srcc_of(dataset)
    value = {"SynFlow": lambda d, i: float(d[i]["synflow"]), "NASWOT": lambda d, i: float(d[i]["nas_wot"]),
             "JacFlow": lambda d, i: jacflow_score(d[i]["synflow"], d[i]["nas_wot"], "mlp_sp")}
    ls = np.array([[np.log1p(float(d[i]["synflow"])) for i in m] for d in (new, score)])
    nw = np.array([[float(d[i]["nas_wot"]) for i in m] for d in (new, score)])
    ok = (nw > -1e7).all(0)
    out = {"models": len(m),
           "log_synflow_new_minus_stored": [float(np.mean(ls[0] - ls[1])), float(np.std(ls[0] - ls[1]))],
           "nas_wot_new_minus_stored": [float(np.mean((nw[0] - nw[1])[ok])), float(np.std((nw[0] - nw[1])[ok]))],
           "nas_wot_not_computable": [int((nw[0] < -1e7).sum()), int((nw[1] < -1e7).sum())]}
    print(f"\n## Offline scores of {dataset}: {len(m)} models of the new run")
    print(f"   new - stored, mean +- spread: log SynFlow {out['log_synflow_new_minus_stored'][0]:+.3f} +- "
          f"{out['log_synflow_new_minus_stored'][1]:.3f}, NASWOT {out['nas_wot_new_minus_stored'][0]:+.2f} +- "
          f"{out['nas_wot_new_minus_stored'][1]:.2f}; NASWOT not computable: {out['nas_wot_not_computable'][0]} new, "
          f"{out['nas_wot_not_computable'][1]} stored")
    print(f"   {'SRCC':9s}{'new scores':>11s}{'stored scores':>15s}{'stored, all models':>20s}")
    for name, of in value.items():
        a, b = (float(spearmanr([of(d, i) for i in m], auc)[0]) for d in (new, score))
        out[name] = {"new": a, "stored": b}
        print(f"   {name:9s}{a:11.3f}{b:15.3f}{table[name]:20.3f}")
    write_json(os.path.join(OUT, f"offline_{dataset}.json"), out, indent=1)
