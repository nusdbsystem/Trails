"""Builds the search space named in the parameters."""
import os
from src.common.constant import Config
from src.search_space.base.space import SpaceWrapper
from src.benchmark.image import ImgScoreQueryApi


def init_search_space(cfg) -> SpaceWrapper:
    """The search space cfg.search_space, built for the dataset cfg.dataset."""

    if cfg.search_space == Config.NB101:
        from .nasbench101.model_params import NB101MacroCfg
        from .nasbench101.space import NasBench101Space
        model_cfg = NB101MacroCfg(
            cfg.space.init_channels,
            cfg.space.num_stacks,
            cfg.space.num_modules_per_stack,
            cfg.data.num_labels)

        base_dir_folder = cfg.base_dir
        local_api = ImgScoreQueryApi(Config.NB101, cfg.dataset)
        return NasBench101Space(
            api_loc=os.path.join(base_dir_folder, "data", cfg.space.api_loc),
            modelCfg=model_cfg,
            loapi=local_api)

    elif cfg.search_space == Config.NB201:
        from .nasbench201.model_params import NB201MacroCfg
        from .nasbench201.space import NasBench201Space
        model_cfg = NB201MacroCfg(
            cfg.space.init_channels,
            cfg.space.init_b_type,
            cfg.space.init_w_type,
            cfg.space.arch_size,
            cfg.data.num_labels)

        base_dir_folder = cfg.base_dir
        return NasBench201Space(os.path.join(base_dir_folder, "data", cfg.space.api_loc), model_cfg)

    elif cfg.search_space == Config.MLPSP:
        from .mlp.space import MlpSpace
        from .mlp.model_params import MlpMacroCfg
        from .mlp.space import DEFAULT_LAYER_CHOICES_20, DEFAULT_LAYER_CHOICES_10
        layer_choices = DEFAULT_LAYER_CHOICES_10 if cfg.data.hidden_choice_len == 10 else DEFAULT_LAYER_CHOICES_20
        model_cfg = MlpMacroCfg(
            cfg.data.nfield,
            cfg.data.nfeat,
            cfg.space.nemb,
            cfg.space.num_layers,
            cfg.data.num_labels,
            layer_choices)
        return MlpSpace(model_cfg)
    else:
        raise ValueError(f"unknown search space: {cfg.search_space}")
