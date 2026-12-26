"""The interface of a training-free metric.

A training-free metric scores a model at initialization, from one mini-batch and without training it. Each
metric of this folder is one class that implements `Metric.score`; `METRICS` in `__init__.py` lists them by
name. The filtering phase calls `Metric.score_timed`, which also measures the time of the computation.
"""
import math
import time
from abc import ABC, abstractmethod

import torch
from torch import nn

# What a score that cannot be computed (NaN, or -infinity) is stored as; +infinity is stored as 1e8.
NOT_COMPUTABLE = -1e8


class Metric(ABC):

    @abstractmethod
    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        """
        Score one model.
        :param arch: the model at initialization, already on `device`
        :param device: "cpu" or "cuda:<n>"
        :param batch_data: one mini-batch: a tensor [batch, channel, height, width] for images,
                           a dict {"id": ..., "value": ...} for tabular data
        :param batch_labels: the labels of the mini-batch
        :param space_name: the search space of the model (Config.MLPSP, Config.NB101 or Config.NB201)
        :return: the score; the higher, the better the model is expected to be
        """
        raise NotImplementedError

    def score_timed(self, arch: nn.Module, device: str, space_name: str, batch_data,
                    batch_labels: torch.Tensor) -> (float, float):
        """
        Score one model and measure how long the computation takes.
        :return: the score, with NaN and infinity replaced by finite numbers (see NOT_COMPUTABLE),
                 and the seconds of the computation (on a GPU: until its work is finished)
        """
        arch.train()
        arch.zero_grad()

        on_gpu = "cuda" in device
        if on_gpu:
            torch.cuda.synchronize()
        begin = time.time()

        score = self.score(arch, device, batch_data, batch_labels, space_name)

        if on_gpu:
            torch.cuda.synchronize()
        seconds = time.time() - begin

        if math.isnan(score):
            score = NOT_COMPUTABLE
        elif math.isinf(score):
            score = 1e8 if score > 0 else NOT_COMPUTABLE
        return score, seconds
