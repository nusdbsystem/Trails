"""Model selection for one dataset under a time budget, outside the database.

    python model_selection/main.py --dataset frappe --budget 60

`--help` lists every parameter; they are defined in src/config.py.
"""

import calendar
import os
import time
from src.common.constant import Config
from src.data.tabular_loader import libsvm_dataloader
from src.config import parse_args


def generate_data_loader():
    """:return: the training, validation and test loader of cfg.dataset, and its number of classes"""
    if cfg.dataset in [Config.c10, Config.c100, Config.imgNet]:
        train_loader, val_loader, class_num = image_loader.get_dataloader(
            train_batch_size=cfg.loader.batch_size,
            test_batch_size=cfg.loader.batch_size,
            dataset=cfg.dataset,
            num_workers=1,
            datadir=os.path.join(cfg.base_dir, "data"))
        test_loader = val_loader
    else:
        train_loader, val_loader, test_loader = libsvm_dataloader(
            cfg=cfg,
            data_dir=cfg.dataset_dir,
            nfield=cfg.data.nfield,
            batch_size=cfg.loader.batch_size)
        class_num = cfg.data.num_labels

    return train_loader, val_loader, test_loader, class_num


def run_with_time_budget(time_budget: float):
    """
    :param time_budget: the time budget of the search, in seconds
    :return: the selected model
    """
    train_loader, val_loader, test_loader, class_num = generate_data_loader()
    data_loader = [train_loader, val_loader, test_loader]

    rms = RunModelSelection(cfg.search_space, cfg, is_simulate=False)
    best_arch, _, _, _, _ = rms.select_model_online(time_budget, data_loader)

    return best_arch


if __name__ == "__main__":
    cfg = parse_args()

    # set the log name
    gmt = time.gmtime()
    ts = calendar.timegm(gmt)
    os.environ.setdefault("log_file_name", cfg.log_name + "_" + str(ts) + ".log")
    os.environ.setdefault("base_dir", cfg.base_dir)

    from src.model_selection import RunModelSelection
    from src.data import image_loader

    run_with_time_budget(cfg.budget)
