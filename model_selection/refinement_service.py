"""
The refinement service of TRAILS: it trains the K models that the filtering phase selected and answers the best.

The database functions model_selection_trails and model_selection_trails_workloads (pg_interface.py) run the
filtering phase inside PostgreSQL and send the K models here (refinement_url in [services] of the config file). The training
data comes from the cache service (cache_service/cache_service.py), which reads the tables <dataset>_train and
<dataset>_valid, so this service can run on another machine, next to the GPU.

    python model_selection/refinement_service.py --device cuda:0        # listens on port 8095
"""
import argparse
import calendar
import os
import time
from typing import List

from sanic import Sanic
from sanic.exceptions import InvalidUsage
from sanic.response import json

ts = calendar.timegm(time.gmtime())
os.environ.setdefault("log_logger_folder_name", "log_refinement_service")
os.environ.setdefault("log_file_name", "refinement_service_" + str(ts) + ".log")
from src.logger import logger
from src.model_selection import RunModelSelection
from src.data.stream_loader import StreamingDataLoader
from src.config import load_config

DEVICE = None  # set by --device; None: the device of the config file


def refinement_phase(u: int, k_models: List, dataset_name: str, config_file: str):
    """
    :param u: epochs per model in the first round
    :param k_models: the ids of the models to train
    :param dataset_name: its tables <dataset_name>_train and <dataset_name>_valid are read through the cache service
    :param config_file: path of the configuration file
    :return: {"best_arch", "best_arch_performance", "training_seconds"}
    """
    cfg = load_config(config_file, dataset_name)
    if DEVICE:
        cfg.device = DEVICE
    train_dataloader = StreamingDataLoader(
        cache_svc_url=cfg.services.cache_url, table_name=f"{dataset_name}_train", name_space="train")
    eval_dataloader = StreamingDataLoader(
        cache_svc_url=cfg.services.cache_url, table_name=f"{dataset_name}_valid", name_space="valid")

    try:
        rms = RunModelSelection(cfg.search_space, cfg, is_simulate=cfg.is_simulate)
        best_arch, best_arch_performance, _, _ = rms.refinement_phase(
            U=u,
            k_models=k_models,
            train_loader=train_dataloader,
            valid_loader=eval_dataloader)
    finally:
        train_dataloader.stop()
        eval_dataloader.stop()
    # training_seconds: the time spent training the selected model after the selection, which the time budget
    # does not cover (RunModelSelection._refine); the caller reports it apart from the time of the search
    logger.info(f"4. [trails] Refinement service: selected {best_arch}, validation AUC {best_arch_performance:.4f}; "
                f"training of the selected model took {rms.training_seconds:.2f} s")
    return {"best_arch": best_arch, "best_arch_performance": best_arch_performance,
            "training_seconds": rms.training_seconds}


app = Sanic("evaApp")


@app.route("/", methods=["POST"])
async def start_refinement_phase(request):
    if not request.json:
        logger.info("Expecting JSON payload")
        raise InvalidUsage("Expecting JSON payload")

    u = request.json.get('u')
    k_models = request.json.get('k_models')
    dataset_name = request.json.get('dataset_name')
    config_file = request.json.get('config_file')

    if u is None or k_models is None or dataset_name is None or config_file is None:
        logger.info(f"Missing 'u', 'k_models', 'dataset_name' or 'config_file' in JSON payload, {request.json}")
        raise InvalidUsage("Missing 'u', 'k_models', 'dataset_name' or 'config_file' in JSON payload")

    result = refinement_phase(u, k_models, dataset_name, config_file)

    return json(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="device to train on, e.g. cuda:0; default: the device of the config file")
    parser.add_argument("--port", type=int, default=8095, help="the port of refinement_url in the config files")
    cli = parser.parse_args()
    DEVICE = cli.device
    app.run(host="0.0.0.0", port=cli.port, single_process=True)
